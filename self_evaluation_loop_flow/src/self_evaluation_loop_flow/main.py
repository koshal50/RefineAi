import os
import re
from datetime import datetime
from typing import Optional

from crewai.flow.flow import Flow, listen, start
from pydantic import BaseModel

from self_evaluation_loop_flow.crews.shakespeare_crew.shakespeare_crew import (
    ShakespeareanXPostCrew,
)


# ── Output directory ──────────────────────────────────────────────
OUTPUT_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "evaluated_Final_output"
)

# ── Emoji regex pattern ──────────────────────────────────────────
EMOJI_PATTERN = re.compile(
    "["
    "\U0001F600-\U0001F64F"  # emoticons
    "\U0001F300-\U0001F5FF"  # symbols & pictographs
    "\U0001F680-\U0001F6FF"  # transport & map symbols
    "\U0001F1E0-\U0001F1FF"  # flags
    "\U00002702-\U000027B0"
    "\U000024C2-\U0001F251"
    "\U0001f926-\U0001f937"
    "\U00010000-\U0010ffff"
    "\u2640-\u2642"
    "\u2600-\u2B55"
    "\u200d"
    "\u23cf"
    "\u23e9"
    "\u231a"
    "\ufe0f"
    "\u3030"
    "]+",
    flags=re.UNICODE,
)


# ── Rule-Based Verifier ──────────────────────────────────────────
def verify_post(post: str) -> dict:
    """
    Rule-based verifier (NO LLM).
    Checks: word count 30-50, character count 180-380, no emojis,
    1-3-1 format (5 lines), pure post only.
    Returns dict with 'valid' (bool) and 'feedback' (str).
    """
    issues = []

    # Clean the post — strip labels/commentary wrappers
    clean = post.strip()
    # Remove wrapping quotes if present
    if (clean.startswith('"') and clean.endswith('"')) or (
        clean.startswith("'") and clean.endswith("'")
    ):
        clean = clean[1:-1].strip()

    # ── Word count check ──────────────────────────────────────
    word_count = len(clean.split())
    if word_count < 30:
        issues.append(
            f"WORD COUNT TOO LOW: {word_count} words (need 30-50). Add {30 - word_count} more words."
        )
    elif word_count > 50:
        issues.append(
            f"WORD COUNT TOO HIGH: {word_count} words (need 30-50). Remove {word_count - 50} words."
        )

    # ── Character count check ─────────────────────────────────
    char_count = len(clean)
    if char_count < 180:
        issues.append(
            f"CHARACTER COUNT TOO LOW: {char_count} characters (need 180-380). Add {180 - char_count} more characters."
        )
    elif char_count > 380:
        issues.append(
            f"CHARACTER COUNT TOO HIGH: {char_count} characters (need 180-380). Remove {char_count - 380} characters."
        )

    # ── Emoji check ───────────────────────────────────────────
    emojis_found = EMOJI_PATTERN.findall(clean)
    if emojis_found:
        issues.append(f"EMOJIS FOUND: Remove these emojis: {''.join(emojis_found)}")

    # ── Line count / 1-3-1 format check ───────────────────────
    lines = [line for line in clean.split("\n") if line.strip()]
    if len(lines) != 5:
        issues.append(
            f"FORMAT ERROR: Post has {len(lines)} non-empty lines, needs exactly 5 "
            f"(1 hook + 3 supporting + 1 summary). "
            f"{'Add' if len(lines) < 5 else 'Remove'} {abs(len(lines) - 5)} line(s)."
        )

    # ── Pure post check (no labels/prefixes) ──────────────────
    bad_prefixes = [
        "here is", "here's", "post:", "output:", "result:",
        "my post", "the post", "final post", "x post",
    ]
    first_words = clean[:50].lower()
    for prefix in bad_prefixes:
        if first_words.startswith(prefix):
            issues.append(
                f"NOT PURE POST: Starts with '{prefix}...'. Output ONLY the post text."
            )
            break

    # ── Build result ──────────────────────────────────────────
    if issues:
        feedback = " | ".join(issues)
        return {"valid": False, "feedback": feedback, "word_count": word_count, "char_count": char_count, "line_count": len(lines)}
    else:
        return {
            "valid": True,
            "feedback": f"Post meets all criteria. {word_count} words, {char_count} characters, {len(lines)} lines, no emojis.",
            "word_count": word_count,
            "char_count": char_count,
            "line_count": len(lines),
        }


class ShakespeareXPostFlowState(BaseModel):
    topic: str = ""
    x_post: str = ""
    first_x_post: str = ""
    feedback: Optional[str] = None
    valid: bool = False
    retry_count: int = 0

    # ── Execution stats ───────────────────────────────────────
    flow_started: int = 0
    flow_completed: int = 0
    generator_crew_started: int = 0
    generator_crew_completed: int = 0
    verifier_runs: int = 0
    tool_uses: int = 0
    generator_agent_started: int = 0
    generator_agent_completed: int = 0
    total_retries: int = 0
    status: str = "Initialized"


class ShakespeareXPostFlow(Flow[ShakespeareXPostFlowState]):

    @start()
    def generate_shakespeare_x_post(self):
        self.state.flow_started += 1
        self.state.status = "Running"
        self._run_generation()

    def _run_generation(self):
        attempt = self.state.retry_count + 1
        print("\n" + "=" * 60)
        print(f"  GENERATING X POST  (Attempt {attempt}/3)")
        print(f"  Topic: {self.state.topic}")
        print("=" * 60)

        self.state.generator_crew_started += 1
        self.state.generator_agent_started += 1

        result = (
            ShakespeareanXPostCrew()
            .crew()
            .kickoff(
                inputs={
                    "topic": self.state.topic,
                    "feedback": self.state.feedback or "None — this is the first attempt.",
                }
            )
        )

        self.state.generator_crew_completed += 1
        self.state.generator_agent_completed += 1

        generated = result.raw.strip()

        # Save the very first generated output
        if self.state.retry_count == 0:
            self.state.first_x_post = generated

        self.state.x_post = generated

        # ── CharacterCounterTool step (programmatic) ──────────
        from self_evaluation_loop_flow.tools.CharacterCounterTool import CharacterCounterTool
        counter = CharacterCounterTool()
        count_result = counter._run(text=generated)
        self.state.tool_uses += 1

        print(f"\n>>> Generated X post (Attempt {attempt}):\n")
        print(generated)
        print(f"\n>>> CharacterCounterTool result:\n{count_result}")

        # ── Rule-based verifier (NOT LLM) ─────────────────────
        print("\n" + "-" * 60)
        print("  RULE-BASED VERIFICATION")
        print("-" * 60)

        verification = verify_post(generated)
        self.state.verifier_runs += 1
        self.state.valid = verification["valid"]
        self.state.feedback = verification["feedback"]
        self.state.retry_count += 1
        self.state.total_retries = self.state.retry_count

        print(f"  Valid: {verification['valid']}")
        print(f"  Word count: {verification['word_count']}")
        print(f"  Char count: {verification['char_count']}")
        print(f"  Line count: {verification['line_count']}")
        print(f"  Feedback: {verification['feedback']}")

        if verification["valid"]:
            self._save_result()
        elif self.state.retry_count >= 3:
            self._max_retry_exceeded()
        else:
            # Retry — feed the feedback back into the generator
            print(f"\n  Retrying with feedback...")
            self._run_generation()

    def _save_result(self):
        self.state.flow_completed += 1
        self.state.status = "Completed Successfully"

        print("\n" + "=" * 60)
        print("  X POST VALIDATED SUCCESSFULLY!")
        print("=" * 60)
        print(f"\n{self.state.x_post}\n")
        print(f"  Word count: {len(self.state.x_post.split())}")
        print("=" * 60)

        self._write_output_file()

    def _max_retry_exceeded(self):
        self.state.flow_completed += 1
        self.state.status = "Max Retries Exceeded (3/3)"

        print("\n" + "=" * 60)
        print("  MAX RETRIES EXCEEDED (3/3)")
        print("=" * 60)
        print(f"  Last X post:\n{self.state.x_post}")
        print(f"\n  Last Feedback: {self.state.feedback}")
        print("=" * 60)

        self._write_output_file()

    def _write_output_file(self):
        """Write the evaluation report to evaluated_Final_output/ folder."""
        os.makedirs(OUTPUT_DIR, exist_ok=True)

        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        filename = f"evaluation_run_{timestamp}.md"
        filepath = os.path.join(OUTPUT_DIR, filename)

        s = self.state

        first_wc = len(s.first_x_post.split())
        final_wc = len(s.x_post.split())
        first_lines = len([l for l in s.first_x_post.split("\n") if l.strip()])
        final_lines = len([l for l in s.x_post.split("\n") if l.strip()])

        report_lines = [
            f"# Self-Evaluation Loop — Run Report",
            f"",
            f"**Topic:** {s.topic}",
            f"**Timestamp:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            f"**Final Status:** {s.status}",
            f"**Total Attempts:** {s.total_retries}",
            f"**Post Valid:** {'Yes' if s.valid else 'No'}",
            "",
            "---",
            "",
            "## Execution Stats",
            "",
            "| Component                     | Started | Executed | Completed | Running | Status                |",
            "|-------------------------------|---------|----------|-----------|---------|-----------------------|",
            f"| **Flow**                      | {s.flow_started}       | {s.flow_started}        | {s.flow_completed}         | 0       | {s.status} |",
            f"| **Generator Crew**            | {s.generator_crew_started}       | {s.generator_crew_started}        | {s.generator_crew_completed}         | 0       | Completed             |",
            f"| **Shakespearean Bard (Agent)** | {s.generator_agent_started}       | {s.generator_agent_started}        | {s.generator_agent_completed}         | 0       | Completed             |",
            f"| **Rule-Based Verifier**       | {s.verifier_runs}       | {s.verifier_runs}        | {s.verifier_runs}         | 0       | Completed             |",
            f"| **CharacterCounterTool**      | {s.tool_uses}       | {s.tool_uses}        | {s.tool_uses}         | 0       | Completed             |",
            f"| **Retry Cycles**              | {s.total_retries}       | {s.total_retries}        | {s.total_retries}         | 0       | {'Valid' if s.valid else 'Invalid'}              |",
            "",
            "---",
            "",
            "## First Generated Output (Attempt 1)",
            "",
            "```",
            s.first_x_post,
            "```",
            "",
            f"- **Word Count:** {first_wc}",
            f"- **Line Count:** {first_lines}",
            f"- **Character Count:** {len(s.first_x_post)}",
            "",
            "---",
            "",
            "## Final Evaluated Output",
            "",
            "```",
            s.x_post,
            "```",
            "",
            f"- **Word Count:** {final_wc}",
            f"- **Line Count:** {final_lines}",
            f"- **Character Count:** {len(s.x_post)}",
            f"- **Valid:** {'Yes' if s.valid else 'No'}",
            "",
        ]

        if s.feedback:
            report_lines += [
                "---",
                "",
                "## Last Verification Feedback",
                "",
                f"> {s.feedback}",
                "",
            ]

        report = "\n".join(report_lines)

        with open(filepath, "w", encoding="utf-8") as f:
            f.write(report)

        print(f"\n{'=' * 60}")
        print(f"  Report saved to: {filepath}")
        print(f"{'=' * 60}")


def kickoff():
    while True:
        topic = input("\nEnter the topic for the Shakespearean X post: ").strip()
        if topic:
            break
        print("  Topic cannot be empty. Please enter a topic.")

    print(f"\n  Starting flow with topic: '{topic}'\n")

    shakespeare_flow = ShakespeareXPostFlow()
    shakespeare_flow.state.topic = topic
    shakespeare_flow.kickoff()


def plot():
    shakespeare_flow = ShakespeareXPostFlow()
    shakespeare_flow.plot()


if __name__ == "__main__":
    kickoff()
    print(f"\n  Starting flow with topic: '{topic}'\n")

    shakespeare_flow = ShakespeareXPostFlow()
    shakespeare_flow.state.topic = topic
    shakespeare_flow.kickoff()


def plot():
    shakespeare_flow = ShakespeareXPostFlow()
    shakespeare_flow.plot()


if __name__ == "__main__":
    kickoff()
