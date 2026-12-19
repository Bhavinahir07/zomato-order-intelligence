import time

from app.llm import MODEL_NAME, generate

PROMPT = (
    "Classify this support ticket into one of: delivery_delay, refund, wrong_item, "
    'payment_failure, food_quality, account. Reply with JSON like {"category": "refund"}.\n'
    "Ticket: my order is very late\nAnswer:"
)

print("Model:", MODEL_NAME)
start = time.time()
print("Answer:", generate(PROMPT))
print("First call, seconds (includes loading the model):", round(time.time() - start, 1))
start = time.time()
print("Answer:", generate(PROMPT))
print("Second call, seconds:", round(time.time() - start, 1))