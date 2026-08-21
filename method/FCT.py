from utils.dataEncapsulator import Img2text, collate_img2text
import torch, argparse, os, datetime, yaml
from torchvision import transforms
from torchinfo import summary
from torch.utils.data import DataLoader
from tqdm import tqdm
import pandas as pd
from module.backbones.transformer.Crossthinking import Fct
from module.backbones.transformer.Transformer import make_trg_mask
from prettytable import PrettyTable
from utils.visualization import check
from utils.WhiteRabbi import sigmoid, save_checkpoint, load_checkpoint, Iou, toxyxyr, par_freeze
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
import train

opt = train.opt
learn = train.learning
class setup(learn):
    def __init__(self, rank, world_size=None):
        super().__init__(rank=rank, world_size=world_size)

        # model setup
        self.model = Fct(channels=3, hidden_dim=64, head_dim=32, window_size=8,
            layers=(2, 2, 6, 2), heads=(3, 6, 12, 24), downscaling_factors=(4, 2, 2, 2),
            dec_voc_size=200022, max_len=opt.max_len, d_model=512, ffn_hidden=1024, n_head=8,
            n_layers=6, drop_prob=0.1, batch=opt.batch_size, device=self.device).to(self.device)
        if opt.checkpoint:
            self.start_epoch, self.start_loss = load_checkpoint(opt.checkpoint, self.model, self.device)
        else:
            self.start_epoch, self.start_loss = 0, 0.
        if opt.Mtmgpu is True:
            self.model = DDP(self.model, device_ids=[self.rank], output_device=self.rank, find_unused_parameters=True)
        summary(self.model)

        # data augment
        input_size = (512, 512)
        self.transform = transforms.Compose([
            transforms.Resize(input_size),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])

        self.loss = torch.nn.CrossEntropyLoss()
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=0.0001, weight_decay=0.001)

        self.TrainingReport = pd.DataFrame(columns=['Epoch', 'Loss'])
        # train mode
        self.freeze_mode = False

    def init_state(self):
        par_freeze.method(self.model, bool=True)

    def data(self, mode='train'):
        if mode == 'train':
            path_data = os.path.join(opt.Main, 'train.json')
        else:
            path_data = os.path.join(opt.Main, 'test.json')
        dataset = Img2text(data_path=path_data, max_length=opt.max_len, transform=self.transform)

        if opt.Mtmgpu is False:
            dataloader = DataLoader(dataset=dataset, batch_size=opt.batch_size, num_workers=opt.workers, collate_fn=collate_img2text,
                                    shuffle=True, drop_last=True, pin_memory=False)
        else:
            self.sampler = torch.utils.data.distributed.DistributedSampler(dataset, shuffle=True)
            dataloader = DataLoader(dataset, batch_size=opt.batch_size, drop_last=True,
                                     collate_fn=collate_img2text,
                                     sampler=self.sampler)

        return dataset, dataloader

    def toward(self, data_dict):
        img, ind, info = data_dict["images"], data_dict["texts"], data_dict["infos"]
        text_input = ind[:, :-1].to(self.device)
        text_mask = make_trg_mask(text_input, 200021, self.device).to(self.device)
        label = ind[:, 1:].to(self.device)
        output = self.model(img, text_input, text_mask)
        loss = self.loss(output, label)
        #print("output", output.argmax(dim=1), "\nlabel", label)
        data_dict["loss"] = loss
        return data_dict

    def alchemy(self, dataset, dataloader):
        table = PrettyTable()
        print("开始进行训练，迭代总次数:{}，一个批次共取出{}个样本，总样本:{}.".format(opt.epoch, opt.batch_size, len(dataset)))

        self.model.train()
        for epoch in range(opt.epoch):
            total_loss = 0.0
            present_continuous = epoch + self.start_epoch
            table.field_names = [f'Epoch {present_continuous + 1}', 'GPU usage', 'Loss']
            pbar = tqdm(total=len(dataloader), colour='yellow', bar_format='{l_bar}{bar:15}{r_bar}', desc=str(self.device))
            if opt.Mtmgpu is True:
                self.sampler.set_epoch(epoch)
            for i, data_dict in enumerate(dataloader):
                GCPUInfo = check(self.device)
                data_dict = self.toward(data_dict)

                self.optimizer.zero_grad()
                data_dict["loss"].backward()
                self.optimizer.step()

                total_loss += data_dict["loss"].item()
                pbar.set_description('Memory usage: {:.2f}MB, loss: {:.5f}'
                  .format(GCPUInfo, data_dict["loss"].item()))
                pbar.update(1)

            pbar.close()
            torch.cuda.empty_cache()

            loss_all = total_loss / (i + 1)
            self.writer.add_scalar("Loss Variation Chart", loss_all, present_continuous + 1)

            self.TrainingReport = pd.concat([self.TrainingReport, pd.DataFrame(
                                    {'Epoch': [present_continuous + 1],
                                    'Loss': [loss_all],
                                    })], ignore_index=True)

            table.add_row(['Train', round(GCPUInfo, 2), round(loss_all, 5)])
            print(table)
            table.clear_rows()

            if opt.Mtmgpu is True:
                if torch.distributed.get_rank() == opt.device:
                    save_checkpoint(epoch, loss_all, self.model, self.save_path, f'checkpoint_{present_continuous + 1}.pt', DDP=True)
            else:
                save_checkpoint(epoch, loss_all, self.model, self.save_path, f'checkpoint_{present_continuous + 1}.pt', DDP=False)

            self.TrainingReport.to_csv(os.path.join(self.resultpath, self.time, 'train_report.csv'), index=False, float_format='%.6f')

    def evaluation(self, dataset, dataloader):
        pass

def main(rank, world_size, mode='train'):
    if opt.Mtmgpu is False:
        start = setup(rank=opt.device)
    else:
        start = setup(rank=rank, world_size=world_size)
    if mode == 'train':
        dataset, dataloader = start.data(mode='train')
        start.alchemy(dataset, dataloader)
    else:
        dataset, dataloader = start.data(mode='test')
        start.evaluation(dataset, dataloader)

if __name__ == '__main__':
    if opt.Mtmgpu is False:
        main(rank=opt.device, world_size=None, mode='train')
    else:
        mp.spawn(main,
                 args=(opt.world_size, 'train'),
                 nprocs=opt.world_size,
                 join=True
                 )
