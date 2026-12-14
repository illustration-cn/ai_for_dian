def answer_question(question: str) -> str:
    """返回一个用于练习的模拟回答。"""

    return f"模拟回答：你刚才问的是“{question}”"


def main() -> None:
    while True:
        question = input("你：").strip()
        if question.lower() in {"quit", "exit"}:
            break
        if not question:
            continue
        print("AI：" + answer_question(question))


if __name__ == "__main__":
    main()
