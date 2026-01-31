import os
import logging

from flask import Flask, render_template, request
from mistralai import Mistral
import dotenv
import numpy as np

dotenv.load_dotenv()

app = Flask(__name__)

client = Mistral(api_key=os.getenv("MISTRAL_API_KEY"))

logging.basicConfig(
    filename='friend_finder.log',
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


seed_nicknames = [
    "Philosopher",
    "Hungry Student",
    "Tech Dreamer",
    "Clash Royale Pro",
    "Manga Fan",
    "Anime Seeker",
    "Sports Enthusiast"
]

seed_texts = [
    "I'm thinking about the purpose of life. It's very interesting and can lead to deep insights and meaningfull conversations with like-minded people.",
    "What is bothering me now is how to get out of the class faster and go for a lunch",
    "I have an interesting idea of tech-based IT project, like to have more free time to experiment and make it work faster!",
    "I'm leading in my class leaderboard for clash royale mobile game, plan to train more and get a place in the competition team",
    "I have found nice manga but read all the chapter available for now - and the next should be published next month... sad...",
    "For the long time seen no interesting anime - plan to check what is available now and maybe spend a day with it!",
    "Tired sitting in the class with the laptop... want to do some sports, maybe badminton or bicycle!"
]

res = client.embeddings.create(
    model="mistral-embed",
    inputs=seed_texts
)
seed_embeddings = [res.data[i].embedding for i in range(len(seed_texts))]

messages_db = [
    {
        "nickname": n,
        "message": m,
        "embedding": e
    }
    for n, m, e in zip(seed_nicknames, seed_texts, seed_embeddings)
]

logger.info(f"Initialized system with {len(messages_db)} demo users")

def cosine_similarity(emb1, emb2):
    norm1 = np.linalg.norm(emb1)
    norm2 = np.linalg.norm(emb2)
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return np.dot(emb1, emb2) / (norm1 * norm2)


def get_embedding(text):
    res = client.embeddings.create(
        model="mistral-embed",
        inputs=[text]
    )
    return res.data[0].embedding


def find_top_3_matches(new_embedding):
    similarities = []
    for entry in messages_db:
        sim = cosine_similarity(new_embedding, entry["embedding"])
        similarities.append((sim, entry))

    similarities.sort(key=lambda x: x[0], reverse=True)
    return similarities[:3]


def filter_with_llm(user_message, user_nickname, top_matches):
    if not top_matches:
        return []

    candidates_text = "\n".join([
        f"- {entry['nickname']}: \"{entry['message']}\" (similarity: {sim:.3f})"
        for sim, entry in top_matches
    ])

    prompt = f"""
A user named "{user_nickname}" posted this message:
"{user_message}"

Here are the top candidates based on cosine similarity:
{candidates_text}

Select ONLY the candidates that truly share similar thoughts, interests, or plans.
Return ONLY their nicknames, one per line.
If none are relevant, return "NONE".
"""

    response = client.chat.complete(
        model="mistral-small-latest",
        messages=[{"role": "user", "content": prompt}]
    )

    llm_response = response.choices[0].message.content.strip()
    logger.info(f"LLM filtering response: {llm_response}")

    if llm_response == "NONE":
        return []

    approved = [line.strip() for line in llm_response.split("\n") if line.strip()]

    results = []
    for sim, entry in top_matches:
        if entry["nickname"] in approved:
            results.append({
                "nickname": entry["nickname"],
                "message": entry["message"],
                "similarity": f"{sim:.3f}"
            })

    return results


@app.route("/", methods=["GET", "POST"])
def main_page():
    recommendations = []
    error_message = None
    success_message = None

    if request.method == "POST":
        nickname = request.form.get("nickname", "").strip()
        message = request.form.get("message", "").strip()

        if not nickname or not message:
            error_message = "Please enter both nickname and message."
        else:
            try:
                new_embedding = get_embedding(message)

                logger.info(
                    f"New message added | Nickname={nickname} | Message={message}"
                )

                if messages_db:
                    top_matches = find_top_3_matches(new_embedding)

                    logger.info("Top-3 cosine similarity results:")
                    for sim, entry in top_matches:
                        logger.info(
                            f"SIM={sim:.4f} | Nickname={entry['nickname']} | Message={entry['message'][:60]}"
                        )

                    recommendations = filter_with_llm(
                        message, nickname, top_matches
                    )

                messages_db.append({
                    "nickname": nickname,
                    "message": message,
                    "embedding": new_embedding
                })

                success_message = f"Your message has been added, {nickname}!"

            except Exception as e:
                logger.error(f"Error processing message: {e}")
                error_message = "An error occurred while processing your message."

    return render_template(
        "friend_finder.html",
        recommendations=recommendations,
        error_message=error_message,
        success_message=success_message,
        total_users=len(messages_db)
    )

if __name__ == "__main__":
    app.run(debug=True)
