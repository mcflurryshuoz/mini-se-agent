"""Strategy injection templates for SE runner."""

# Reminder to add to user message when strategy is injected in system prompt
STRATEGY_REMINDER = """

Remember: Please strictly follow the solution strategy provided.
"""

STRATEGY_TRANSITIONS = {
    "planning": {
        "system": """

The following is a SOLUTION STRATEGY. Use it as reference to execute and complete the CURRENT task successfully. Follow its intent and key steps, adapt details as needed to the current repository/state.

<solution_strategy>
{content}
</solution_strategy>
""",
        "user": """

The following is a SOLUTION STRATEGY. Use it as reference to execute and complete the CURRENT task successfully. Follow its intent and key steps, adapt details as needed to the current repository/state.

<solution_strategy>
{content}
</solution_strategy>
""",
    },
    "summary": {
        "system": """

The following is a SOLUTION STRATEGY. Use it as reference to execute and complete the CURRENT task successfully. Follow its intent and key steps, adapt details as needed to the current repository/state.

<solution_strategy>
{content}
</solution_strategy>
""",
        "user": """

The following is a SOLUTION STRATEGY. Use it as reference to execute and complete the CURRENT task successfully. Follow its intent and key steps, adapt details as needed to the current repository/state.

<solution_strategy>
{content}
</solution_strategy>
""",
    },
    "abstract": {
        "system": """

The following is a DEMONSTRATION TRAJECTORY. Use it as reference to execute and complete the CURRENT task successfully. Follow its intent and key steps, adapt details as needed to the current repository/state

<demonstration_trajectory>
{content}
</demonstration_trajectory>
""",
        "user": """

The following is a DEMONSTRATION TRAJECTORY. Use it as reference to execute and complete the CURRENT task successfully. Follow its intent and key steps, adapt details as needed to the current repository/state

<demonstration_trajectory>
{content}
</demonstration_trajectory>
""",
    },
    "both": {
        "system": """

The following contains (1) a SOLUTION STRATEGY and (2) a DEMONSTRATION TRAJECTORY. Use them as reference to execute and complete the CURRENT task successfully. Follow their intent and key steps, adapt details as needed to the current repository/state.

<solution_strategy_and_demonstration>
{content}
</solution_strategy_and_demonstration>
""",
        "user": """

The following contains (1) a SOLUTION STRATEGY and (2) a DEMONSTRATION TRAJECTORY. Use them as reference to execute and complete the CURRENT task successfully. Follow their intent and key steps, adapt details as needed to the current repository/state.

<solution_strategy_and_demonstration>
{content}
</solution_strategy_and_demonstration>
""",
    },
}

