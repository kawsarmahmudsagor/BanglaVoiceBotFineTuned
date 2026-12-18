class ToolFailure(Exception):
    """A tool refused or could not do what was asked. The message is in Bangla and
    goes back to the LLM as the tool's result (see registry.run_tool)."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message
