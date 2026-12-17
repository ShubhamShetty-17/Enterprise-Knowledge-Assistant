"""Run a call on a main model and fall back to a second one when it fails.

No LangChain imports here, so it can be tested with plain fakes.
"""
import logging

logger = logging.getLogger("contextiq.llm")


class RoutedLLM:
    """Looks like a chat model to the rest of the app: `.invoke()` and `.with_structured_output()`.

    Any error from the main model (rate limit, outage, bad structured output, unknown model name)
    sends the same call to the fallback. If both fail, the fallback's error is raised.
    """

    def __init__(self, primary, fallback, primary_name: str = "primary", fallback_name: str = "fallback",
                 primary_structured: dict | None = None, fallback_structured: dict | None = None):
        self.primary, self.fallback = primary, fallback
        self.primary_name, self.fallback_name = primary_name, fallback_name
        # Extra keyword arguments for each side's with_structured_output (for example method="json_schema").
        self.primary_structured = primary_structured or {}
        self.fallback_structured = fallback_structured or {}

    def _run(self, call_primary, call_fallback):
        first_error = None
        try:
            result = call_primary()
            if result is not None:
                return result
            logger.warning("%s returned nothing; trying %s", self.primary_name, self.fallback_name)
        except Exception as error:
            first_error = error
            logger.warning("%s failed (%s: %s); trying %s", self.primary_name,
                           type(error).__name__, str(error)[:120], self.fallback_name)
        try:
            return call_fallback()
        except Exception as second_error:
            if first_error is None:
                raise
            # Keep both messages: callers look for "429" / "quota" in the text to tell a rate limit
            # from a real failure, and the first error may be the one that says so.
            raise RuntimeError(f"{self.primary_name}: {first_error} | {self.fallback_name}: {second_error}") from second_error

    def invoke(self, prompt):
        return self._run(lambda: self.primary.invoke(prompt), lambda: self.fallback.invoke(prompt))

    @staticmethod
    def _structured(model, schema, extra: dict):
        """Ask for structured output with the extra options; if the model class rejects them, use defaults."""
        if extra:
            try:
                return model.with_structured_output(schema, **extra)
            except (TypeError, ValueError, NotImplementedError):
                logger.warning("structured-output options %s not supported; using defaults", extra)
        return model.with_structured_output(schema)

    def with_structured_output(self, schema):
        return RoutedLLM(
            self._structured(self.primary, schema, self.primary_structured),
            self._structured(self.fallback, schema, self.fallback_structured),
            self.primary_name, self.fallback_name,
        )
