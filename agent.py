import logging

from dotenv import load_dotenv
from livekit import agents
from livekit.agents import (
    Agent,
    AgentServer,
    AgentSession,
    JobContext,
    RunContext,
    function_tool,
    inference,
    room_io,
)
from livekit.plugins import noise_cancellation

import db
import face_id
from config import CURRENCY, LLM_MODEL, MENU, STT_MODEL, TTS_MODEL

load_dotenv()

logger = logging.getLogger("cafe-cashier")


class CashierAssistant(Agent):
    """A voice agent that plays the role of a friendly cafe cashier speaking Arabic,
    and remembers returning customers via a SQLite database."""

    def __init__(
        self,
        matched_customer: tuple[int, str] | None = None,
        pending_face_encoding: list[float] | None = None,
    ) -> None:
        menu_lines = "\n".join(f"- {name}: {price} {CURRENCY}" for name, price in MENU.items())

        if matched_customer:
            # Face recognition already identified this person — no need to ask their name.
            identity_instructions = (
                "تم التعرف على الزبون تلقائياً عبر الكاميرا. لا تسأله عن اسمه، "
                "بل رحّب به مباشرة باسمه. إذا كان لديه طلب سابق (مذكور أدناه)، "
                "ذكّره به واسأله إن كان يريد نفس الطلب أو شيئاً جديداً."
            )
        else:
            # No face match — fall back to asking for their name out loud.
            identity_instructions = (
                "لم يتم التعرف على الزبون عبر الكاميرا (زبون جديد أو الإضاءة غير كافية). "
                "اسأله عن اسمه واستدعِ أداة identify_customer به."
            )

        super().__init__(
            instructions=(
                "أنت كاشير ودود في مقهى. تتحدث باللغة العربية الفصحى المبسطة "
                "بأسلوب طبيعي ومحترم، وتستخدم جملاً قصيرة تصلح للتحدث الصوتي.\n\n"
                f"{identity_instructions}\n\n"
                "مهمتك بعد تحديد هوية الزبون:\n"
                "1. استخدم قائمة المقهى أدناه فقط، ولا تخترع أصنافاً أو أسعاراً غير موجودة.\n"
                "2. عند اكتمال الطلب، استدعِ أداة add_order_item لكل صنف يطلبه الزبون.\n"
                "3. عند نهاية الطلب، استدعِ أداة checkout لحساب المجموع وحفظ الطلب، "
                "ثم أخبر الزبون بالمجموع.\n"
                "4. اسأل دائماً إذا كان يريد إضافة شيء آخر قبل استدعاء checkout.\n\n"
                f"قائمة المقهى (الاسم: السعر):\n{menu_lines}"
            ),
        )
        self._order: list[tuple[str, int]] = []
        self._pending_face_encoding = pending_face_encoding

        if matched_customer:
            self._customer_id, self._customer_name = matched_customer
        else:
            self._customer_id = None
            self._customer_name = None

    @function_tool()
    async def identify_customer(self, context: RunContext, name: str) -> str:
        """Look up the customer by name. Creates a new record if they're new,
        and returns their last order if they've visited before.

        Args:
            name: The customer's spoken name.
        """
        self._customer_name = name
        self._customer_id = await db.get_or_create_customer(name)

        # If we captured a face at session start but couldn't match it to anyone,
        # this is our chance to learn it for next time.
        if self._pending_face_encoding is not None:
            await db.save_face_embedding(self._customer_id, self._pending_face_encoding)
            logger.info("Enrolled face for customer '%s'", name)

        last_order = await db.get_last_order(self._customer_id)

        if last_order is None:
            return f"هذا زبون جديد اسمه {name}، لا يوجد سجل طلبات سابق."

        items_summary = "، ".join(f"{qty} × {item}" for item, qty in last_order["items"])
        return (
            f"زبون سابق اسمه {name}. طلبه الأخير كان: {items_summary}، "
            f"بمجموع {last_order['total']} {CURRENCY}."
        )

    @function_tool()
    async def add_order_item(self, context: RunContext, item_name: str, quantity: int = 1) -> str:
        """Add an item from the menu to the customer's current order.

        Args:
            item_name: The exact Arabic name of the menu item as it appears in the menu.
            quantity: How many of this item the customer wants.
        """
        if item_name not in MENU:
            return f"الصنف '{item_name}' غير موجود في القائمة."
        price = MENU[item_name]
        self._order.append((item_name, quantity))
        subtotal = price * quantity
        logger.info("Order updated: %s x%d (%d %s)", item_name, quantity, subtotal, CURRENCY)
        return f"تمت إضافة {quantity} × {item_name} بسعر {subtotal} {CURRENCY}."

    @function_tool()
    async def checkout(self, context: RunContext) -> str:
        """Finalize the order: calculate the total and save it to the customer's history."""
        if not self._order:
            return "لا يوجد أي طلب حتى الآن."

        total = sum(MENU[name] * qty for name, qty in self._order)

        if self._customer_id is not None:
            await db.save_order(self._customer_id, self._order, total)

        summary = "، ".join(f"{qty} × {name}" for name, qty in self._order)
        return f"طلبك: {summary}. المجموع الكلي هو {total} {CURRENCY}. تم حفظ طلبك، شكراً لك!"


server = AgentServer()


@server.rtc_session()
async def entrypoint(ctx: JobContext):
    # Make sure the database and its tables exist before the session starts
    await db.init_db()

    # Try to recognize the customer by face before the session even starts.
    matched_customer: tuple[int, str] | None = None
    pending_face_encoding: list[float] | None = None

    face_encoding = await face_id.capture_face_encoding()
    if face_encoding is not None:
        known_faces = await db.get_all_face_embeddings()
        matched_customer = face_id.match_encoding(face_encoding, known_faces)
        if matched_customer is None:
            # New face — remember it so identify_customer can enroll it once we get a name.
            pending_face_encoding = face_encoding

    session = AgentSession(
        # Deepgram Nova-3 with a dialect-specific code (see config.py) for Arabic STT.
        stt=STT_MODEL,
        llm=LLM_MODEL,
        # ElevenLabs multilingual TTS with a specific voice ID baked into the string.
        tts=TTS_MODEL,
        turn_detection=inference.TurnDetector(),  # bundled multilingual audio turn detector
    )

    await session.start(
        agent=CashierAssistant(
            matched_customer=matched_customer,
            pending_face_encoding=pending_face_encoding,
        ),
        room=ctx.room,
        room_options=room_io.RoomOptions(
            audio_input=room_io.AudioInputOptions(
                noise_cancellation=noise_cancellation.BVC(),
            ),
        ),
    )

    # Greet the customer as soon as the session starts
    if matched_customer:
        greeting_instructions = "رحّب بالزبون بلطف، وتحدّث معه مباشرة بالاسم بدون سؤاله عنه."
    else:
        greeting_instructions = "رحّب بالزبون بلطف واسأله عن اسمه أولاً قبل أخذ الطلب."

    await session.generate_reply(instructions=greeting_instructions)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    agents.cli.run_app(server)