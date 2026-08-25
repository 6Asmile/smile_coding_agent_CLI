"""集中读取模型配置，避免业务代码到处访问环境变量。"""

import os
from dataclasses import dataclass
from functools import lru_cache

from dotenv import load_dotenv


@dataclass(frozen=True, slots=True)
class Settings:
    """Coding Agent 当前阶段所需的最小配置。"""

    anthropic_api_key: str
    anthropic_base_url: str
    model_id: str
    session_database_url: str = ""

    @classmethod
    def from_env(cls) -> "Settings":
        """从项目根目录的 .env 和系统环境变量加载配置。"""

        load_dotenv()

        api_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
        base_url = os.getenv("ANTHROPIC_BASE_URL", "").strip()
        model_id = os.getenv("MODEL_ID", "").strip()
        session_database_url = os.getenv("SESSION_DATABASE_URL", "").strip()

        missing = [
            name
            for name, value in {
                "ANTHROPIC_API_KEY": api_key,
                "ANTHROPIC_BASE_URL": base_url,
                "MODEL_ID": model_id,
            }.items()
            if not value
        ]
        if missing:
            missing_names = ", ".join(missing)
            raise RuntimeError(f"缺少模型配置：{missing_names}")

        return cls(
            anthropic_api_key=api_key,
            anthropic_base_url=base_url,
            model_id=model_id,
            session_database_url=session_database_url,
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """缓存只读配置，确保一次进程中只解析一次 .env。"""

    return Settings.from_env()
