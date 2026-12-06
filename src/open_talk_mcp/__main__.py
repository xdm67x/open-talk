from open_talk_mcp.server import main

# Guarded: discover() imports every module of the package, including this one.
if __name__ == "__main__":
    main()
