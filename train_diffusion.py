import os
import torch
from numpy.f2py.crackfortran import tabchar
from torch.nn import functional as F
import numpy as np
from torch.utils.tensorboard import SummaryWriter
import shutil  # 导入 shutil 模块用于文件复制

from os.path import join as pjoin
from torch.distributions import Categorical
import json
import clip

# 导入自定义模块
import options.option_diffusion as option_diffusion  # 扩散模型配置
import models.vaesan as vaesan  # VAE-SAN模型
import utils.utils_model as utils_model  # 模型相关工具函数
import utils.eval_mola as eval_mola  # MoLA评估函数
from dataset import dataset_DiT_train  # 训练数据集
from dataset import dataset_TM_eval  # 评估数据集
from dataset import dataset_latent_token  # VAE编码数据集
import models.t2m_latent_diffusion as latent_diffusion  # 潜在扩散模型
from options.get_eval_option import get_opt  # 获取评估配置
from models.evaluator_wrapper import EvaluatorModelWrapper  # 评估模型包装器
import warnings

warnings.filterwarnings('ignore')

from utils.lr import CosineAnnealingLR, InverseLR  # 学习率调度器
from models.vaesan import SANDiscriminator  # 引入判别器在第二阶段

##### ---- Exp dirs ---- #####
# 解析命令行参数、设置随机种子
args = option_diffusion.get_args_parser()
torch.manual_seed(args.seed)

# Add device argument support
if not hasattr(args, 'device'):
    args.device = 'cuda' if torch.cuda.is_available() else 'cpu'
device = torch.device(args.device)

# 创建输出目录和VAE目录
args.out_dir = os.path.join(args.out_dir, f'{args.exp_name}')
args.vae_dir = os.path.join(
    "/root/data1/Datasets/KIT-ML" if args.dataname == 'kit' else "/root/data1/Datasets/HumanML3D", f'{args.vae_name}')
os.makedirs(args.out_dir, exist_ok=True)
os.makedirs(args.vae_dir, exist_ok=True)

##### ---- Logger ---- #####
logger = utils_model.get_logger(args.out_dir, f'train_{args.exp_name}_stage2.log')
logger.info(json.dumps(vars(args), indent=4, sort_keys=True))  # 存放 TensorBoard 日志
writer = SummaryWriter(log_dir=args.out_dir)

##### ---- Code Backup ---- #####
# 定义备份目录的路径
backup_dir = os.path.join(args.out_dir, 'code_backup')

# 检查备份目录是否已存在，防止重复备份
if not os.path.exists(backup_dir):
    print(f"Backing up source code to {backup_dir}")
    # 定义需要忽略的文件和目录模式
    ignore_patterns = shutil.ignore_patterns(
        'output*',  # 忽略 output 目录
        '**/__pycache__',  # 忽略所有 __pycache__ 目录
        '*.pyc', 'ViT-B-32.pt'  # 忽略所有 .pyc 文件
    )
    # 执行拷贝
    shutil.copytree('.', backup_dir, ignore=ignore_patterns)
else:
    print(f"Code backup already exists at {backup_dir}")
##### ---- Dataloader ---- #####
# 训练集：潜在空间token
train_loader_token = dataset_latent_token.DATALoader(args.dataname, 1, unit_length=2 ** args.down_t)

from utils.word_vectorizer import WordVectorizer

w_vectorizer = WordVectorizer('./glove', 'our_vab')
val_loader = dataset_TM_eval.DATALoader(args.dataname, False, 32, w_vectorizer)

dataset_opt_path = 'checkpoints/kit/Comp_v6_KLD005/opt.txt' if args.dataname == 'kit' else 'checkpoints/t2m/Comp_v6_KLD005/opt.txt'

wrapper_opt = get_opt(dataset_opt_path, device)
eval_wrapper = EvaluatorModelWrapper(wrapper_opt)

##### ---- Network ---- #####
# 加载CLIP模型用于文本特征提取
clip_model, clip_preprocess = clip.load("ViT-B/32", device=device, jit=False)
clip.model.convert_weights(clip_model)
clip_model.eval()
for p in clip_model.parameters():
    p.requires_grad = False

# 第一阶段模型：VAE-SAN
stage1_model = vaesan.HumanVAESAN(args,
                                  args.latent_dim,
                                  args.output_emb_width,
                                  args.down_t,
                                  args.stride_t,
                                  args.width,
                                  args.depth,
                                  args.dilation_growth_rate).to(device)

# 第二阶段模型：潜在扩散模型
stage2_model = latent_diffusion.Text2Motion_LatentDiffusion(args,
                                                            io_channels=args.latent_dim,
                                                            patch_size=1,
                                                            embed_dim=args.clip_dim,
                                                            cond_token_dim=0,
                                                            project_cond_tokens=False,
                                                            global_cond_dim=512,
                                                            project_global_cond=False,
                                                            input_concat_dim=0,
                                                            prepend_cond_dim=0,
                                                            depth=args.num_depth,
                                                            num_heads=args.num_head
                                                            ).to(device)

# 使用 args 中的参数保持架构一致性
latent_discriminator = SANDiscriminator(
    input_emb_width=args.latent_dim,
    output_emb_width=args.output_emb_width,
    down_t=args.down_t,
    stride_t=args.stride_t,
    width=args.width,
    depth=args.depth,
    activation='leakyrelu',  # vaesan 默认使用 leakyrelu
    norm=None
).to(device)


# 文本投影 head（从 CLIP 输出映射到 proj_dim）
text_proj = torch.nn.Sequential(
    torch.nn.Linear(clip_model.visual.output_dim if hasattr(clip_model, 'visual') else 512,args.clip_dim), # safe fallback
    torch.nn.ReLU(),
    torch.nn.Linear(args.clip_dim, args.clip_dim)
).to(device)
# motion latent 投影 head（从 latent_dim 映射到 proj_dim）
motion_proj = torch.nn.Sequential(
    torch.nn.Linear(args.latent_dim,args.clip_dim),
    torch.nn.ReLU(),
    torch.nn.Linear(args.clip_dim, args.clip_dim)
).to(device)

def count_parameters(model):
    return sum(param.numel() for param in model.parameters() if param.requires_grad)


print(f"Stage1 trainable parameters: {count_parameters(stage1_model)}")
print(f"Stage2 trainable parameters: {count_parameters(stage2_model)}")
print(f"Latent Discriminator trainable parameters: {count_parameters(latent_discriminator)}")
##### ---- Resume & Load VAE ---- #####
print('loading checkpoint from {}'.format(args.resume_vae))
ckpt = torch.load(args.resume_vae, map_location='cpu')
stage1_model.load_state_dict(ckpt['net'], strict=True)
stage1_model.eval()

if args.resume_dit is not None:
    print('loading transformer checkpoint from {}'.format(args.resume_dit))
    ckpt = torch.load(args.resume_dit, map_location='cpu')
    stage2_model.load_state_dict(ckpt['stage2_model'], strict=True)
stage2_model.train()

##### ---- Optimizer & Scheduler ---- #####
from torch.optim import AdamW

# G (Generator) 的优化器
g_params = list(stage2_model.parameters()) + list(text_proj.parameters())+ list(motion_proj.parameters())
g_optimizer = AdamW(lr=args.lr, params=g_params, betas=(0.9, 0.99))
g_scheduler = CosineAnnealingLR(g_optimizer, max_epochs=args.total_iter, warmup_epochs=args.warm_up_epochs,
                                warmup_start_lr=1.0e-8, eta_min=1.0e-6)

# D (Discriminator) 的优化器 (使用与 train_vaesan.py 相同的 betas)
d_optimizer = AdamW(lr=args.lr, params=latent_discriminator.parameters(), betas=(0.9, 0.99))
d_scheduler = CosineAnnealingLR(d_optimizer, max_epochs=args.total_iter, warmup_epochs=args.warm_up_epochs,
                                warmup_start_lr=1.0e-8, eta_min=1.0e-6)
# optimizer = AdamW(lr=args.lr, params=stage2_model.parameters(), betas=(0.9, 0.99))
# scheduler = CosineAnnealingLR(optimizer, max_epochs=args.total_iter, warmup_epochs=args.warm_up_epochs, warmup_start_lr=1.0e-8, eta_min=1.0e-6)

##### ---- Optimization goals ---- #####
loss_ce = torch.nn.CrossEntropyLoss()  # 交叉熵损失
loss_dif = torch.nn.MSELoss(reduction='mean')  # 均方误差损失

# === 对比损失函数 ===
def info_nce_loss(a, b, temperature=0.07):
    # a,b: [B, D]
    a = F.normalize(a, dim=-1)
    b = F.normalize(b, dim=-1)
    logits = torch.matmul(a, b.t()) / temperature
    labels = torch.arange(a.size(0), device=a.device)
    loss_a2b = F.cross_entropy(logits, labels)
    loss_b2a = F.cross_entropy(logits.t(), labels)
    return (loss_a2b + loss_b2a) * 0.5

nb_iter, avg_loss_diffusion, avg_acc = 0, 0., 0.
right_num = 0

##### ---- get code ---- #####
# 将训练数据通过VAE编码并保存潜在表示
# print("Get latent code from VAE stage1 model")
# for batch in train_loader_token:
#     pose, name = batch
#     pose = pose.to(device).float()
#     z = stage1_model.encode(pose)
#     z = z.cpu().detach().numpy()
#     np.save(pjoin(args.vae_dir, name[0] +'.npy'), z)

train_loader = dataset_DiT_train.DATALoader(args.dataname, args.batch_size, args.latent_dim, args.vae_name,
                                            unit_length=2 ** args.down_t)
train_loader_iter = dataset_DiT_train.cycle(train_loader)

##### ---- Training ---- #####
nb_iter, avg_loss_mse, avg_loss_g_gan, avg_loss_d,avg_loss_c = 0, 0., 0., 0.,0.
best_fid = 1000
best_iter = 0
best_div = 100
best_top1 = 0
best_top2 = 0
best_top3 = 0
best_matching = 100

while nb_iter <= args.total_iter:
    batch = next(train_loader_iter)
    clip_text, m_tokens, m_tokens_len = batch

    m_tokens = m_tokens.to(device).float()
    bs = m_tokens.shape[0]
    # target 是 "真实" 的潜变量
    target = m_tokens[..., :m_tokens_len.max().item()].to(device)  #动作真实值

    text = clip.tokenize(clip_text, truncate=True).to(device)
    feat_clip_text = clip_model.encode_text(text).float() #文本向量(64,512)

    # 训练 G 时，我们需要计算梯度，所以开启
    stage2_model.train()
    latent_discriminator.eval()  # D 冻结

    noise, noise_pred, pred_original_sample = stage2_model(target, feat_clip_text, m_tokens_len)  # （64，16，50）噪声、预测的噪声、预测的运动
    loss_diffusion = loss_dif(noise, noise_pred)

    pred_original_sample = pred_original_sample.permute(0, 2, 1)  # BCT -> BTC(64,16,50)->(64,50,16)
    # 对抗器的损失
    g_loss_gan = latent_discriminator(pred_original_sample, target='gen', flg_train=True)
    # === 新增部分：对比损失 ===
    # (1) 将生成的潜在特征进行池化以获得全局语义向量（与文本特征对齐）
    fake_motion = pred_original_sample.mean(dim=1)  # [B, T, C] → [B, C] (64,50,16)->(64,16)
    #真实运动数据
    if target.dim() == 3 and target.size(1) == args.latent_dim:
        # target is [B, C, T] -> permute
        real_latent = target.permute(0, 2, 1)  # [B, T, C]
    else:
        real_latent = target  # assume already [B, T, C]
    real_motion_pooled = real_latent.mean(dim=1)  # [B, C]

    text_embed_proj = text_proj(feat_clip_text)  # [B, proj_dim]
    real_motion_proj = motion_proj(real_motion_pooled)  # [B, proj_dim]
    fake_motion_proj = motion_proj(fake_motion)  # [B, proj_dim]

    # === 计算 contrastive loss: 优先以 text<->real 为主，再加上 text<->fake（权重小） ===
    contrast_real_loss = info_nce_loss(text_embed_proj, real_motion_proj, temperature=0.07)
    contrast_fake_loss = info_nce_loss(text_embed_proj, fake_motion_proj, temperature=0.07)
    # 推荐权重：让 real_loss 更大权重，fake_loss 小一点
    lambda_real = 1.0
    lambda_fake = 0.1
    contrast_loss = lambda_real * contrast_real_loss + lambda_fake * contrast_fake_loss
    # === 组合 G 的总损失 ===
    lambda_contrast = 0.02  # 可调参数，建议 0.05～0.2 之间试验

    g_loss = loss_diffusion + args.gan_weight * g_loss_gan + lambda_contrast * contrast_loss #总的损失
    # 组合 G 的总损失
    # g_loss = loss_diffusion + args.gan_weight * g_loss_gan

    g_optimizer.zero_grad()
    g_loss.backward()
    g_optimizer.step()
    g_scheduler.step()

    # 训练 D 时，G 冻结
    stage2_model.eval()
    latent_discriminator.train()
    # 1. D 的 "real" 损失
    target = target.permute(0, 2, 1)
    d_loss_real = latent_discriminator(target, target='real', flg_train=True)

    # 2. D 的 "fake" 损失
    #    fake_latents 是 G 生成的，并且要 .detach() 以免梯度传回 G
    fake_latents = pred_original_sample.detach()
    d_loss_fake = latent_discriminator(fake_latents, target='fake', flg_train=True)

    # 3. 组合 D 的总损失
    d_loss = args.gan_weight * (d_loss_real + d_loss_fake)

    # 4. D 反向传播
    d_optimizer.zero_grad()
    d_loss.backward()
    d_optimizer.step()
    d_scheduler.step()
    # --- 日志记录 ---
    avg_loss_diffusion += loss_diffusion.item()
    avg_loss_g_gan += (args.gan_weight * g_loss_gan).item()
    avg_loss_d += d_loss.item()
    avg_loss_c += (lambda_contrast * contrast_loss).item()
    # 记录到 TensorBoard
    writer.add_scalar('Train/Loss_Diffusion', loss_diffusion.item(), nb_iter)
    writer.add_scalar('Train/Learning_Rate', g_optimizer.param_groups[0]['lr'], nb_iter)

    # avg_loss_diffusion += loss_diffusion.item()
    nb_iter += 1

    if nb_iter % args.print_iter == 0:
        avg_loss_diffusion /= args.print_iter
        avg_loss_g_gan /= args.print_iter
        avg_loss_d /= args.print_iter
        avg_loss_c /= args.print_iter
        msg = f"Train. Iter {nb_iter} : Loss_MSE. {avg_loss_diffusion:.5f} | Loss_G_GAN. {avg_loss_g_gan:.5f} | Loss_D. {avg_loss_d:.5f} | Loss_C. {avg_loss_c:.5f}"
        logger.info(msg)
        # logger.info(f"Train. Iter {nb_iter} : Loss. {avg_loss_diffusion:.5f}")
        avg_loss_diffusion, avg_loss_g_gan, avg_loss_d = 0., 0., 0.
        right_num = 0

    if nb_iter % args.eval_iter == 0:
        best_fid, best_iter, best_div, best_top1, best_top2, best_top3, best_matching, logger = eval_mola.evaluation_stage2(
            args.out_dir, val_loader, stage1_model, stage2_model, logger, nb_iter, best_fid, best_iter, best_div,
            best_top1, best_top2, best_top3, best_matching, clip_model=clip_model, eval_wrapper=eval_wrapper,writer=writer)

    if nb_iter == args.total_iter:
        msg_final = f"Train. Iter {best_iter} : FID. {best_fid:.5f}, Diversity. {best_div:.4f}, TOP1. {best_top1:.4f}, TOP2. {best_top2:.4f}, TOP3. {best_top3:.4f}"
        logger.info(msg_final)
        break
