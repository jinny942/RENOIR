import argparse
import datetime
import os

import matplotlib.pyplot as plt
import numpy as np
import torch.nn as nn
from PIL import Image
from tqdm import tqdm
from sklearn.manifold import TSNE
import matplotlib.patches as mpatches

import torch
from torchvision import transforms
from torch.utils.data import DataLoader

from renoir_pipeline.models.thermal.direct_low.cgan.dcnator import Dcnator
from renoir_pipeline.models.thermal.direct_low.cgan.facades1 import test as facade_test_ds, transform
from renoir_pipeline.models.thermal.direct_low.cgan.generator import *


def parse_args():
    parser = argparse.ArgumentParser(description='Run inference on TR->IR pix2pix model')
    parser.add_argument('--data-root', default='dataset_1to2', help='Dataset root that contains test folder')
    parser.add_argument('--test-dir', default='test', help='Test split directory name')
    parser.add_argument('--save-dir', default='./models', help='Model input folder')
    parser.add_argument('--generator', choices=['conv', 'upsample', 'bicubic', 'bicubic5'], default='conv',
                        help='Generator version to use for inference')
    parser.add_argument('--result-dir', default='results/test_1', help='Folder for generated images')
    return parser.parse_args()


def print_header():
    os.system('cls' if os.name == 'nt' else 'clear')
    print("=" * 80)
    print("THE SYSTEM MACHINE LEARNING FOR BOILING".center(80))
    print("=" * 80)
    print(f"File: {'test.py'}".center(80))
    print(f"Date: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}".center(80))
    print("=" * 80)
    print("Generate fake images for TR->IR translation from a saved Pix2Pix generator.")
    print("=" * 80)


def generate_images(test_dl, model_gen, device, out_dir):
    count = 0
    space = []
    os.makedirs(out_dir, exist_ok=True)

    with torch.no_grad():
        for a, _ in tqdm(test_dl):
            fake_imgs = model_gen(a.to(device)).detach().cpu().squeeze()
            count += 1
            fake = transforms.functional.to_pil_image(0.5 * fake_imgs + 0.5)
            fake.save(os.path.join(out_dir, "fake_" + str(count) + ".png"))
            space.append(torch.flatten(fake_imgs))

    space = torch.stack(space, dim=0).cpu().numpy().squeeze()
    return np.stack(space, axis=0).squeeze()


def main():
    print_header()
    args = parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    path2img_test = os.path.join(args.data_root, args.test_dir)
    if not os.path.exists(path2img_test):
        raise FileNotFoundError(f'Missing test path: {path2img_test}')

    test_ds = facade_test_ds(path2img_test, transform=transform)
    test_dl = DataLoader(test_ds, batch_size=1, shuffle=False)

    if args.generator == 'upsample':
        model_gen = GeneratorUpsample().to(device)
    elif args.generator == 'bicubic':
        model_gen = GeneratorBicubic().to(device)
    elif args.generator == 'bicubic5':
        model_gen = GeneratorBicubic5().to(device)
    else:
        model_gen = Generator().to(device)
    model_dis = Dcnator().to(device)

    def initialize_weights(model):
        if isinstance(model, nn.Conv2d):
            nn.init.normal_(model.weight.data, 0.0, 0.02)

    model_gen.apply(initialize_weights)
    model_dis.apply(initialize_weights)

    path2weights_gen = os.path.join(args.save_dir, 'weights_gen.pt')
    if not os.path.exists(path2weights_gen):
        raise FileNotFoundError(f'Model weights not found: {path2weights_gen}')

    weights = torch.load(path2weights_gen)
    model_gen.load_state_dict(weights)
    model_gen.eval()

    generate_images(test_dl, model_gen, device, args.result_dir)


if __name__ == '__main__':
    main()


'''
test_cases = {
    'test': 'tester/test',
}

test_datasets = {}
test_dataloaders = {}

for test_case, path in test_cases.items():
    test_datasets[test_case] = FacadeDataset(path, transform=transform)
    test_dataloaders[test_case] = DataLoader(test_datasets[test_case], batch_size=1, shuffle=False)
'''

''' t-sne algorithem
spaces = {}

for test_case in test_cases.keys():
    spaces[test_case] = generate_images(test_dataloaders[test_case], model_gen, device)
    print("Waiting for 100 seconds...")
    time.sleep(100)

x2 = spaces['1533_CHF']
x3 = spaces['1613_CHF']
whole = np.concatenate([x2, x3], axis=0)
whole = whole.squeeze()
name = []
for i in range(1650):
    name.append("1533kW/$m^2$, CHF")
for i in range(1650):
    name.append("1613kW/$m^2$, CHF")

tsne = TSNE(n_components=2, perplexity=10)
cluster = np.array(tsne.fit_transform(np.array(whole)))

color_map = {
    "1533kW/$m^2$, CHF": "green",
    "1613kW/$m^2$, CHF": "blue",
}

colors = [color_map[name] for name in name]

start = 0
end = 1650

for label, color in color_map.items():
    plt.scatter(
        cluster[start:end, 0],
        cluster[start:end, 1],
        alpha=0.5,
        c=color,
        label=label,
    )
    start += 1650
    end += 1650

legend_elements = [
    mpatches.Patch(color=color, label=label) for label, color in color_map.items()
]

plt.legend(handles=legend_elements, loc='upper left')
plt.show()
'''
