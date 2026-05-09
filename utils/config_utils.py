import yaml


def load_config(config_path):

    with open(config_path, "r") as file:

        config = yaml.safe_load(file)

    return config


if __name__ == "__main__":

    segmentation_config = load_config(
        "configs/segmentation_config.yaml"
    )

    training_config = load_config(
        "configs/training_config.yaml"
    )

    depth_config = load_config(
        "configs/depth_config.yaml"
    )

    print("\nSEGMENTATION CONFIG:")
    print(segmentation_config)

    print("\nTRAINING CONFIG:")
    print(training_config)

    print("\nDEPTH CONFIG:")
    print(depth_config) 