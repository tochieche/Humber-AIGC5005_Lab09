import argparse
from pathlib import Path

from huggingface_hub import HfApi


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model_id")
    parser.add_argument("space_id")
    args = parser.parse_args()
    if not Path("model/config.json").exists():
        raise SystemExit("Run the experiments first.")
    api = HfApi()
    api.create_repo(args.model_id, exist_ok=True, private=False)
    api.upload_folder(repo_id=args.model_id, folder_path="model")
    app = Path("space/app.py")
    app.write_text(app.read_text().replace("REPLACE_WITH_MODEL_ID", args.model_id))
    api.create_repo(
        args.space_id,
        repo_type="space",
        space_sdk="gradio",
        exist_ok=True,
        private=False,
    )
    api.upload_folder(repo_id=args.space_id, folder_path="space", repo_type="space")
    print(f"https://huggingface.co/{args.model_id}")
    print(f"https://huggingface.co/spaces/{args.space_id}")


if __name__ == "__main__":
    main()
