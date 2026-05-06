import argparse

from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic

from documentation_agent import DocumentationAgent


def main():
    load_dotenv()

    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=str, required=True, help="要件定義したい内容")
    parser.add_argument("--k", type=int, default=None, help="生成するペルソナ数")
    args = parser.parse_args()

    llm = ChatAnthropic(model="claude-opus-4-7")
    agent = DocumentationAgent(llm=llm, k=args.k)

    result = agent.run(args.task)
    print("\n=== 要件定義書 ===")
    print(result)


if __name__ == "__main__":
    main()
