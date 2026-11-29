class MatchStats:
    """Tracks coding session telemetry as football match statistics."""

    def __init__(self):
        self.goals = 0
        self.red_cards = 0
        self.yellow_cards = 0
        self.substitutions = 0

    def reset(self):
        self.goals = 0
        self.red_cards = 0
        self.yellow_cards = 0
        self.substitutions = 0

    def record(self, text):
        """Update match stats from a summarized event string."""
        if text == "Task started":
            self.reset()
        elif text.startswith("Command finished (exit 0)"):
            self.goals += 1
        elif text.startswith("Command finished (exit ") or text.startswith("Error:"):
            self.red_cards += 1
        elif text.startswith("Warning:"):
            self.yellow_cards += 1
        elif text == "Patch applied":
            self.substitutions += 1

    def scoreline(self):
        """Return a concise live scoreline string for LLM prompt context."""
        return (
            f"Match stats: {self.goals} goals, {self.red_cards} red cards, "
            f"{self.yellow_cards} yellow cards, {self.substitutions} substitutions"
        )

    def full_time_summary(self):
        """Return a full-time match report string."""
        return f"Full-time whistle! {self.scoreline()}"
