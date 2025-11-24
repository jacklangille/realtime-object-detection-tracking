from app.core.runtime import run
from app.extra.config import DATA_DIR, MODEL_DIR
from app.extra.utils import parse_args


def main():
    args = parse_args()

    if args.video is None:
        video = DATA_DIR / "airplane.mp4"
    else:
        video = DATA_DIR / f"{args.video}.mp4"

    if args.weights is None:
        weights_path = MODEL_DIR / "yolo11s.pt"
    else:
        weights_path = MODEL_DIR / f"{args.weights}.pt"

    run(source=video, weights_path=weights_path)


if __name__ == "__main__":
    main()
