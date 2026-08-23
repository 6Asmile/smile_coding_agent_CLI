"""Coding Agent 的按需 Skill 加载机制。"""

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

# Harness 项目根目录。
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Skill 与 Agent 可修改的工作区分离。
DEFAULT_SKILLS_ROOT = (PROJECT_ROOT / "skills").resolve()

# Skill 名称只允许小写字母、数字和单个连字符分段。
SKILL_NAME_PATTERN = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")

# 防止单个 Skill 正文无限膨胀并直接挤占模型上下文。
MAX_SKILL_CHARS = 30_000


@dataclass(
    frozen=True,
    slots=True,
)
class SkillManifest:
    """
    Skill 的第一层元数据。

    这里只保存名称、描述和文件路径，
    不在系统提示词中保存完整 Skill 正文。
    """

    name: str
    description: str
    manifest_path: Path


def parse_skill_frontmatter(
    text: str,
) -> tuple[dict[str, Any], str]:
    """
    解析 SKILL.md 顶部的 YAML frontmatter。

    返回：
        metadata：YAML 元数据；
        body：frontmatter 后面的 Markdown 正文。
    """

    # 兼容某些 Windows 编辑器写入的 UTF-8 BOM。
    normalized_text = text.lstrip("\ufeff")
    lines = normalized_text.splitlines()

    if not lines or lines[0].strip() != "---":
        raise ValueError("SKILL.md 必须以 YAML frontmatter 开始")

    closing_index: int | None = None

    for index in range(1, len(lines)):
        if lines[index].strip() == "---":
            closing_index = index
            break

    if closing_index is None:
        raise ValueError("SKILL.md 缺少 frontmatter 结束标记 ---")

    metadata_text = "\n".join(lines[1:closing_index])
    body = "\n".join(lines[closing_index + 1 :]).strip()

    try:
        raw_metadata = yaml.safe_load(metadata_text) or {}
    except yaml.YAMLError as error:
        raise ValueError(f"SKILL.md frontmatter 不是合法 YAML：{error}") from error

    if not isinstance(raw_metadata, dict):
        raise TypeError("SKILL.md frontmatter 必须是 YAML 对象")

    if not body:
        raise ValueError("SKILL.md 正文不能为空")

    return raw_metadata, body


class SkillLoader:
    """
    扫描 Skill 目录并按需加载完整内容。

    scan：
        只建立 Skill 元数据目录。

    catalog：
        生成适合放进系统提示词的简短目录。

    load：
        根据 Skill 名称读取完整 SKILL.md。
    """

    def __init__(
        self,
        skills_root: Path = DEFAULT_SKILLS_ROOT,
    ) -> None:
        self._skills_root = skills_root.resolve()
        self._skills: dict[str, SkillManifest] = {}

    @property
    def manifests(
        self,
    ) -> tuple[SkillManifest, ...]:
        """返回当前已经扫描到的 Skill 清单。"""

        return tuple(self._skills.values())

    def scan(
        self,
    ) -> tuple[SkillManifest, ...]:
        """扫描 skills/*/SKILL.md 并验证元数据。"""

        if not self._skills_root.exists():
            self._skills = {}
            return ()

        if not self._skills_root.is_dir():
            raise ValueError(f"Skill 根路径不是目录：{self._skills_root}")

        next_skills: dict[str, SkillManifest] = {}

        manifest_paths = sorted(self._skills_root.glob("*/SKILL.md"))

        for manifest_path in manifest_paths:
            resolved_manifest = manifest_path.resolve()

            # 防止符号链接把扫描路径引到 skills 根目录之外。
            if self._skills_root not in resolved_manifest.parents:
                raise ValueError(f"Skill 文件逃逸出 Skill 根目录：{manifest_path}")

            raw_text = resolved_manifest.read_text(
                encoding="utf-8",
            )

            if len(raw_text) > MAX_SKILL_CHARS:
                raise ValueError(
                    f"Skill 文件过大：{manifest_path}，最多允许 {MAX_SKILL_CHARS} 个字符"
                )

            metadata, _ = parse_skill_frontmatter(raw_text)

            raw_name = metadata.get("name")
            raw_description = metadata.get("description")

            if not isinstance(raw_name, str):
                raise TypeError(f"Skill 缺少字符串 name：{manifest_path}")

            name = raw_name.strip()

            if not SKILL_NAME_PATTERN.fullmatch(name):
                raise ValueError(f"Skill name 只能使用小写字母、数字和连字符：{name}")

            # 目录名和 Skill name 保持一致，
            # 避免同一个 Skill 出现两个身份。
            if name != manifest_path.parent.name:
                raise ValueError(
                    "Skill name 必须与目录名一致："
                    f"name={name}，"
                    f"directory={manifest_path.parent.name}"
                )

            if not isinstance(
                raw_description,
                str,
            ):
                raise TypeError(f"Skill 缺少字符串 description：{manifest_path}")

            description = raw_description.strip()

            if not description:
                raise ValueError(f"Skill description 不能为空：{name}")

            if name in next_skills:
                raise ValueError(f"Skill name 重复：{name}")

            next_skills[name] = SkillManifest(
                name=name,
                description=description,
                manifest_path=resolved_manifest,
            )

        # 所有 Skill 都验证成功后再整体替换，
        # 防止扫描到一半失败而留下半套状态。
        self._skills = next_skills

        return self.manifests

    def catalog(self) -> str:
        """
        生成 Skill 第一层目录。

        目录只包含 name 和 description，
        不包含完整 SKILL.md 正文。
        """

        if not self._skills:
            return "当前没有可用 Skill"

        lines = ["可用 Skills："]

        for manifest in self._skills.values():
            lines.append(f"- {manifest.name}: {manifest.description}")

        return "\n".join(lines)

    def load(
        self,
        name: str,
    ) -> str:
        """按名称读取完整 SKILL.md。"""

        if not isinstance(name, str):
            raise TypeError("Skill name 必须是字符串")

        normalized_name = name.strip()

        manifest = self._skills.get(normalized_name)

        if manifest is None:
            available_names = ", ".join(self._skills) or "无"

            raise ValueError(f"未知 Skill：{normalized_name}；可用 Skill：{available_names}")

        resolved_manifest = manifest.manifest_path.resolve()

        if self._skills_root not in resolved_manifest.parents:
            raise ValueError("Skill 文件已经逃逸出 Skill 根目录")

        raw_text = resolved_manifest.read_text(
            encoding="utf-8",
        )

        # Skill 可能在 scan 之后、load 之前被外部修改，
        # 所以真正向模型返回内容时再次检查大小。
        if len(raw_text) > MAX_SKILL_CHARS:
            raise ValueError(
                f"Skill 文件过大：{normalized_name}，最多允许 {MAX_SKILL_CHARS} 个字符"
            )

        return raw_text
