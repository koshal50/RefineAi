from typing import Type

from crewai.tools import BaseTool
from pydantic import BaseModel, Field


class CharacterCounterInput(BaseModel):
    """Input schema for CharacterCounterTool."""

    text: str = Field(..., description="The string to count characters and words in.")


class CharacterCounterTool(BaseTool):
    name: str = "Character Counter Tool"
    description: str = (
        "Counts the number of characters and words in a given string. "
        "Use this tool to verify your post meets the WORD COUNT requirement (30-50 words) "
        "and CHARACTER COUNT requirement (180-380 characters). "
        "Always use this tool before submitting your final post."
    )
    
    args_schema: Type[BaseModel] = CharacterCounterInput

    def _run(self, text: str) -> str:
        character_count = len(text)
        word_count = len(text.split())
        lines = [line for line in text.strip().split("\n") if line.strip()]
        line_count = len(lines)

        word_valid = 30 <= word_count <= 50
        char_valid = 180 <= character_count <= 380

        result_parts = [
            f"=== WORD COUNT: {word_count} words — {'VALID' if word_valid else 'INVALID'} (need 30-50 words) ===",
            f"=== CHARACTER COUNT: {character_count} characters — {'VALID' if char_valid else 'INVALID'} (need 180-380 characters) ===",
            f"Line count: {line_count} lines",
        ]

        if not word_valid:
            if word_count < 30:
                result_parts.append(
                    f"ACTION REQUIRED: You need {30 - word_count} MORE words. "
                    f"Make each of your 5 lines longer with more descriptive words."
                )
            else:
                result_parts.append(
                    f"ACTION REQUIRED: You need to REMOVE {word_count - 50} words. "
                    f"Shorten some lines."
                )

        if not char_valid:
            if character_count < 180:
                result_parts.append(
                    f"ACTION REQUIRED: You need {180 - character_count} MORE characters. "
                    f"Use longer, more descriptive words and phrases."
                )
            else:
                result_parts.append(
                    f"ACTION REQUIRED: You need to REMOVE {character_count - 380} characters."
                )

        if word_valid and char_valid:
            result_parts.append("ALL CHECKS PASSED — you may submit this post.")
        else:
            result_parts.append("DO NOT SUBMIT — rewrite the post and check again.")

        return "\n".join(result_parts)
