import argparse
import datetime
import os
import time

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from rich.progress import Progress
from torch.utils.data import DataLoader

from renoir_pipeline.models.thermal.direct_low.cgan.dcnator import Dcnator
from renoir_pipeline.models.thermal.direct_low.cgan.facades1 import transform, train as facade_train_ds
from renoir_pipeline.models.thermal.direct_low.cgan.generator import *


def parse_args():
    parser = argparse.ArgumentParser(description='Train TR->IR pix2pix model')
    parser.add_argument('--data-root', default='dataset_1to2', help='Dataset root that contains train/test folders')
    parser.add_argument('--train-dir', default='train', help='Train split directory name')
    parser.add_argument('--test-dir', default='test', help='Test split directory name')
    parser.add_argument('--batch-size', type=int, default=1, help='Batch size')
    parser.add_argument('--epochs', type=int, default=100, help='Number of training epochs')
    parser.add_argument('--save-dir', default='./models', help='Model output folder')
    parser.add_argument('--generator', choices=['conv', 'upsample', 'bicubic', 'bicubic5'], default='conv',
                        help='Generator version to use')
    parser.add_argument('--pixel-loss', choices=['l1', 'mse'], default='l1',
                        help='Pixel reconstruction loss')
    parser.add_argument('--lambda-pixel', type=float, default=100.0,
                        help='Weight for pixel reconstruction loss')
    parser.add_argument('--lambda-ssim', type=float, default=0.0,
                        help='Weight for SSIM loss, computed as 1 - SSIM on [0, 1] images')
    parser.add_argument('--show-plots', action='store_true', default=False, help='Show loss plot after training')
    return parser.parse_args()


def print_header():
    os.system('cls' if os.name == 'nt' else 'clear')
    print("=" * 80)
    print("THE SYSTEM MACHINE LEARNING FOR BOILING".center(80))
    print("=" * 80)
    print(f"File: {'train.py'}".center(80))
    print(f"Date: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}".center(80))
    print("=" * 80)
    print("UNet generator + discriminator training for TR->IR Pix2Pix translation.")
    print("=" * 80)


def ssim_loss(fake, real, window_size=11):
    fake = (fake + 1.0) * 0.5
    real = (real + 1.0) * 0.5

    padding = window_size // 2
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2

    mu_fake = torch.nn.functional.avg_pool2d(fake, window_size, stride=1, padding=padding)
    mu_real = torch.nn.functional.avg_pool2d(real, window_size, stride=1, padding=padding)

    mu_fake_sq = mu_fake.pow(2)
    mu_real_sq = mu_real.pow(2)
    mu_fake_real = mu_fake * mu_real

    sigma_fake_sq = torch.nn.functional.avg_pool2d(fake * fake, window_size, stride=1, padding=padding) - mu_fake_sq
    sigma_real_sq = torch.nn.functional.avg_pool2d(real * real, window_size, stride=1, padding=padding) - mu_real_sq
    sigma_fake_real = torch.nn.functional.avg_pool2d(fake * real, window_size, stride=1, padding=padding) - mu_fake_real

    ssim_map = ((2 * mu_fake_real + c1) * (2 * sigma_fake_real + c2)) / (
        (mu_fake_sq + mu_real_sq + c1) * (sigma_fake_sq + sigma_real_sq + c2)
    )
    return 1.0 - ssim_map.mean()


def main():
    print_header()
    args = parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    path2img = os.path.join(args.data_root, args.train_dir)
    path2img_test = os.path.join(args.data_root, args.test_dir)

    for path in [path2img, path2img_test]:
        if not os.path.exists(path):
            raise FileNotFoundError(f'Missing dataset path: {path}')

    train_ds = facade_train_ds(path2img, transform=transform)
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=False)
    test_ds = facade_train_ds(path2img_test, transform=transform)
    test_dl = DataLoader(test_ds, batch_size=1, shuffle=False)

    if len(train_dl) == 0:
        raise ValueError(f'No training images found in {path2img}')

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
        classname = model.__class__.__name__
        if classname.find('Conv') != -1:
            nn.init.normal_(model.weight.data, 0.0, 0.02)

    model_gen.apply(initialize_weights)
    model_dis.apply(initialize_weights)

    loss_func_gan = nn.BCELoss()
    if args.pixel_loss == 'mse':
        loss_func_pix = nn.MSELoss()
    else:
        loss_func_pix = nn.L1Loss()

    lambda_pixel = args.lambda_pixel
    lambda_ssim = args.lambda_ssim
    lr = 2e-4
    beta1 = 0.5
    beta2 = 0.999
    num_epochs = args.epochs

    opt_dis = torch.optim.Adam(model_dis.parameters(), lr=lr, betas=(beta1, beta2))
    opt_gen = torch.optim.Adam(model_gen.parameters(), lr=lr, betas=(beta1, beta2))

    model_gen.train()
    model_dis.train()
    batch_count = 0
    start_time = time.time()
    loss_hist = {'gen': [], 'dis': []}

    with Progress() as p:
        task1 = p.add_task("[cyan]Training...", total=max(len(train_dl) * num_epochs, 1))
        for epoch in range(num_epochs):
            for real_a, real_b in train_dl:
                ba_si = real_a.size(0)

                model_gen.zero_grad()
                fake_b = model_gen(real_a.to(device))
                out_dis = model_dis(fake_b, real_b.to(device))
                real_label = torch.ones((ba_si, *out_dis.shape[1:]), requires_grad=False).to(device)
                gen_loss = loss_func_gan(out_dis, real_label)
                pixel_loss = loss_func_pix(fake_b, real_b.to(device))
                structure_loss = ssim_loss(fake_b, real_b.to(device)) if lambda_ssim else 0.0
                g_loss = gen_loss + lambda_pixel * pixel_loss + lambda_ssim * structure_loss
                g_loss.backward()
                opt_gen.step()

                model_dis.zero_grad()
                out_dis = model_dis(real_b.to(device), real_a.to(device))
                real_label = torch.ones((ba_si, *out_dis.shape[1:]), requires_grad=False).to(device)
                real_loss = loss_func_gan(out_dis, real_label)
                out_dis = model_dis(fake_b.detach(), real_a.to(device))
                fake_label = torch.zeros((ba_si, *out_dis.shape[1:]), requires_grad=False).to(device)
                fake_loss = loss_func_gan(out_dis, fake_label)
                d_loss = (real_loss + fake_loss) / 2.
                d_loss.backward()
                opt_dis.step()

                loss_hist['gen'].append(g_loss.item())
                loss_hist['dis'].append(d_loss.item())
                batch_count += 1
                p.update(task1, advance=1)

                if batch_count % len(train_dl) == 0:
                    ssim_log = structure_loss.item() if lambda_ssim else 0.0
                    p.console.print(
                        f'Epoch: {epoch}, '
                        f'G_Loss: {g_loss.item():.6f}, '
                        f'D_Loss: {d_loss.item():.6f}, '
                        f'Pixel_Loss: {pixel_loss.item():.6f}, '
                        f'SSIM_Loss: {ssim_log:.6f}, '
                        f'time: {(time.time() - start_time) / 60:.2f} min'
                    )

    if args.show_plots:
        plt.figure(figsize=(10, 5))
        plt.title('Loss Progress')
        plt.plot(loss_hist['gen'], label='Gen. Loss')
        plt.plot(loss_hist['dis'], label='Dis. Loss')
        plt.xlabel('Batch count')
        plt.ylabel('Loss')
        plt.legend()
        plt.show()

    os.makedirs(args.save_dir, exist_ok=True)
    path2weights_gen = os.path.join(args.save_dir, 'weights_gen.pt')
    path2weights_dis = os.path.join(args.save_dir, 'weights_dis.pt')
    torch.save(model_gen.state_dict(), path2weights_gen)
    torch.save(model_dis.state_dict(), path2weights_dis)

    weights = torch.load(path2weights_gen)
    model_gen.load_state_dict(weights)
    model_gen.eval()

    with torch.no_grad():
        for real_a, real_b in test_dl:
            fake_imgs = model_gen(real_a.to(device)).detach().cpu()
            real_imgs = real_a
            break

    plt.figure(figsize=(15, 15))
    i = 0
    plt.subplot(1, 2, i + 1)
    plt.imshow(transforms.ToPILImage()(0.5 * real_imgs[i] + 0.5))
    plt.axis('off')
    plt.subplot(1, 2, i + 2)
    plt.imshow(transforms.ToPILImage()(0.5 * fake_imgs[i] + 0.5))
    plt.axis('off')
    if args.show_plots:
        plt.show()


if __name__ == '__main__':
    main()
