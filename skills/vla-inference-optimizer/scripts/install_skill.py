import argparse
from pathlib import Path

from _bootstrap import SKILL


def install(destination):
    destination = Path(destination).expanduser().resolve()
    if destination.is_relative_to(SKILL):
        raise ValueError("discovery directory must be outside the skill to avoid a recursive link")
    link = destination / SKILL.name
    if link.is_symlink() and link.resolve() == SKILL:
        return link
    if link.exists() or link.is_symlink():
        raise FileExistsError(f"refusing to replace existing skill: {link}")
    destination.mkdir(parents=True, exist_ok=True)
    link.symlink_to(SKILL, target_is_directory=True)
    return link


def main():
    parser = argparse.ArgumentParser(description="Link the skill while retaining its complete resources.")
    parser.add_argument("--destination", type=Path, required=True,
                        help="Workspace discovery directory, outside this skill (e.g. <workspace>/.agents/skills)")
    args = parser.parse_args()
    print(install(args.destination))
    print("The link includes the bundled toolkit. Open the chosen discovery scope in Codex.")


if __name__ == "__main__":
    main()
