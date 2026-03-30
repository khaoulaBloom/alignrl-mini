def reward_function(text):
    score = 0

    if len(text) > 30:
        score += 1
    if "you" in text.lower():
        score += 1
    if "." in text:
        score += 1

    return score