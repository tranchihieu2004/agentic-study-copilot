from sqlalchemy import select
from sqlalchemy.orm import Session

from app.database.models.conversation import Conversation

_MAX_THREAD_ID = 64  # conversations.thread_id column size


class ConversationRepository:
    """Data access layer for Conversation records; thread_id is the LangGraph thread."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def get_by_thread_id(self, thread_id: str) -> Conversation | None:
        return self.session.scalar(select(Conversation).where(Conversation.thread_id == thread_id))

    def get_or_create(self, thread_id: str, course_id: int | None = None) -> Conversation:
        if not thread_id or len(thread_id) > _MAX_THREAD_ID:
            raise ValueError(f"thread_id must be 1-{_MAX_THREAD_ID} characters.")
        conversation = self.get_by_thread_id(thread_id)
        if conversation is not None:
            return conversation
        conversation = Conversation(thread_id=thread_id, course_id=course_id)
        self.session.add(conversation)
        self.session.flush()
        return conversation
