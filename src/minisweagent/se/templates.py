"""Strategy injection templates for SE runner."""

# Reminder to add to user message when strategy is injected in system prompt
STRATEGY_REMINDER = """

Remember: Please strictly follow the solution strategy provided.
"""

STRATEGY_TRANSITIONS = {
    "planning": {
        "system": """

This is a solution strategy for this problem. Please follow the strategy below:

<follow_strategy>
{content}
</follow_strategy>
""",
        "user": """

This is a solution strategy for this problem. Please follow the strategy below:

<follow_strategy>
{content}
</follow_strategy>
""",
    },
    "summary": {
        "system": """

This is a solution strategy set based on previous attempts. Please follow the strategy below:

<follow_strategy>
{content}
</follow_strategy>
""",
        "user": """

This is a solution strategy set based on previous attempts. Please follow the strategy below:

<follow_strategy>
{content}
</follow_strategy>
""",
    },
    "abstract": {
        "system": """

This is a solution trajectory set based on previous attempts. Please follow the trajectory below:

<follow_trajectory>
{content}
</follow_trajectory>
""",
        "user": """

This is a solution trajectory set based on previous attempts. Please follow the trajectory below:

<follow_trajectory>
{content}
</follow_trajectory>
""",
    },
    "both": {
        "system": """

This is a solution strategy and corresponding trajectory set based on previous attempts. Please follow the strategy and trajectory below:

<follow_strategy_and_trajectory>
{content}
</follow_strategy_and_trajectory>
""",
        "user": """

This is a solution strategy and corresponding trajectory set based on previous attempts. Please follow the strategy and trajectory below:

<follow_strategy_and_trajectory>
{content}
</follow_strategy_and_trajectory>
""",
    },
}

