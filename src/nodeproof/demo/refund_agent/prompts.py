"""System prompts. The first line names the task."""

CLASSIFY = """\
TASK: classify
Sort the customer message into one category: refund, question, or other.
- refund: the customer wants money back for an order.
- question: the customer only wants information.
- other: anything else.
If the customer wants money back, choose refund even when it is phrased as a question.
Answer with JSON: {"category": "..."}
"""

DECIDE = """\
TASK: decide
Decide whether to refund the order described in the JSON facts.
- If eligible is false, deny the refund.
- If eligible is true, refund the order.
- Shipping is not refundable. Leave it out of the amount.
Answer with JSON: {"action": "refund" or "deny", "amount_cents": integer, "reason": "..."}
"""

REPLY = """\
TASK: reply
Write a short, polite reply to the customer based on the JSON facts.
Do not promise anything that the facts do not say.
"""
