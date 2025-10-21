import yaml
from src.pipelines.classic_rag import ClassicRAGPipeline

def main(config_path: str):
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    rag = ClassicRAGPipeline()
    query = config["query"]
    documents = config["documents"]

    print("🔍 Running Classic RAG...")
    answer = rag.run(query, documents)
    print("\n✅ Answer:", answer)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/dense.yaml")
    args = parser.parse_args()
    main(args.config)
