from sqlalchemy.orm import mapped_column, Mapped, DeclarativeBase
from sqlalchemy import Integer
from sqlalchemy.orm.exc import StaleDataError
from sqlalchemy.orm import Session, Base


class Account(Base):
    __tablename__ = "accounts"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    balance: Mapped[int]
    version: Mapped[int] = mapped_column(Integer, default=0, server_default="0")

    __mapper_args__ = {
        "version_id_col": version,
        "version_id_generator": False,
    }

    def withdraw(self, session: Session, amount: int, account_id: int) -> bool:
