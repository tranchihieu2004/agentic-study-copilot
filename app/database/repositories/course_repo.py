from sqlalchemy import select
from sqlalchemy.orm import Session

from app.database.models.document import Course


class CourseRepository:
    """Data access layer for Course records."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def get_by_code(self, code: str) -> Course | None:
        return self.session.scalar(select(Course).where(Course.code == code))

    def get_or_create(self, code: str, name: str, description: str | None = None) -> Course:
        course = self.get_by_code(code)
        if course is not None:
            return course
        course = Course(code=code, name=name, description=description)
        self.session.add(course)
        self.session.flush()
        return course
