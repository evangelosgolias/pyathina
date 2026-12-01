import sys


def main() -> int | None:
    if len(sys.argv) > 1 and sys.argv[1] == "cli":
        from .cli import main as cli_main

        return cli_main(sys.argv[2:])
    from .main import main as gui_main

    gui_main()
    return None


if __name__ == "__main__":
    raise SystemExit(main())
