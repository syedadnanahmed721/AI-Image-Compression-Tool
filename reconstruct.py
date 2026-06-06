import matplotlib.pyplot as plt

def show_comparison(original,
                    reconstructed):

    fig, axes = plt.subplots(
        1, 2, figsize=(10,5)
    )

    axes[0].imshow(original,
                   cmap='gray')

    axes[0].set_title("Original")

    axes[1].imshow(reconstructed,
                   cmap='gray')

    axes[1].set_title("Reconstructed")

    plt.show()