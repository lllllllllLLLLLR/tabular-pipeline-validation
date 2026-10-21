import torch
import torchvision
from torchvision.models.detection.fcos import FCOSClassificationHead
import torchvision.transforms.functional as F
from tokam2d_utils import TokamDataset
import random

class FCOS(torch.nn.Module):
    def __init__(self):
        super().__init__()  
        self.model = torchvision.models.detection.fcos_resnet50_fpn(
            weights="DEFAULT",  
            detections_per_img=500,  
            score_thresh=0.05        
        )

        num_anchors = self.model.head.classification_head.num_anchors 
        in_channels = self.model.head.classification_head.conv[0].in_channels
        self.model.head.classification_head = FCOSClassificationHead(
            in_channels=in_channels, 
            num_anchors=num_anchors, 
            num_classes=2
        )

    def forward(self, x, targets=None): 
        if self.training:
            return self.model(x, targets) 
        else:
            predictions = self.model(x) 
            processed_preds = [] 

            for p in predictions:
                boxes = p["boxes"]
                if len(boxes) > 0: 
                    cx = (boxes[:, 0] + boxes[:, 2]) / 2
                    cy = (boxes[:, 1] + boxes[:, 3]) / 2
                    w = boxes[:, 2] - boxes[:, 0]
                    h = boxes[:, 3] - boxes[:, 1] 
 
                    w = w * 1.05
                    h = h * 1.05
                     
                    new_boxes = torch.stack([
                        cx - w / 2, cy - h / 2, 
                        cx + w / 2, cy + h / 2
                    ], dim=1)
                else:
                    new_boxes = boxes
                    
                processed_preds.append({"boxes": new_boxes, "scores": p["scores"]})
                
            return processed_preds

def collate_fn(batch):
    return tuple(zip(*batch))

def apply_mosaic_augmentation(images, targets):
    if len(images) < 4:
        return images, targets
        
    mosaic_images = []
    mosaic_targets = []
    device = images[0].device
     
    for i in range(0, len(images) - 3, 4):
        imgs = images[i:i+4]
        tgts = targets[i:i+4]
        
        c, h, w = imgs[0].shape
        half_h, half_w = h // 2, w // 2
         
        mosaic_img = torch.zeros((c, h, w), dtype=imgs[0].dtype, device=device)
        mosaic_boxes = []
        mosaic_labels = []
         
        mosaic_img[:, :half_h, :half_w] = F.resize(imgs[0], [half_h, half_w])
        if len(tgts[0]["boxes"]) > 0:
            b0 = tgts[0]["boxes"].clone() / 2.0
            mosaic_boxes.append(b0)
            mosaic_labels.append(tgts[0]["labels"])
             
        mosaic_img[:, :half_h, half_w:] = F.resize(imgs[1], [half_h, half_w])
        if len(tgts[1]["boxes"]) > 0:
            b1 = tgts[1]["boxes"].clone() / 2.0
            b1[:, [0, 2]] += half_w   
            mosaic_boxes.append(b1)
            mosaic_labels.append(tgts[1]["labels"])
             
        mosaic_img[:, half_h:, :half_w] = F.resize(imgs[2], [half_h, half_w])
        if len(tgts[2]["boxes"]) > 0:
            b2 = tgts[2]["boxes"].clone() / 2.0
            b2[:, [1, 3]] += half_h   
            mosaic_boxes.append(b2)
            mosaic_labels.append(tgts[2]["labels"])
             
        mosaic_img[:, half_h:, half_w:] = F.resize(imgs[3], [half_h, half_w])
        if len(tgts[3]["boxes"]) > 0:
            b3 = tgts[3]["boxes"].clone() / 2.0
            b3[:, [0, 2]] += half_w
            b3[:, [1, 3]] += half_h
            mosaic_boxes.append(b3)
            mosaic_labels.append(tgts[3]["labels"])
            
        mosaic_images.append(mosaic_img)
        
        if len(mosaic_boxes) > 0:
            mosaic_targets.append({
                "boxes": torch.cat(mosaic_boxes, dim=0),
                "labels": torch.cat(mosaic_labels, dim=0)
            })
        else:
            mosaic_targets.append({
                "boxes": torch.zeros((0, 4), device=device),
                "labels": torch.zeros((0,), dtype=torch.int64, device=device)
            })
             
    return mosaic_images + images[:2], mosaic_targets + targets[:2]


def train_model(training_dir):
    print(f"Loading data from {training_dir}...")

    train_dataset = TokamDataset(training_dir) 
    train_dataloader = torch.utils.data.DataLoader(
        train_dataset, batch_size=4, collate_fn=collate_fn, shuffle=True
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = FCOS().to(device)
    model.train()
 
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    max_epochs = 25

    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=13, T_mult=2
    )

    for epoch in range(max_epochs):
        epoch_loss = 0
        for images, targets in train_dataloader:
            images = [im.to(device) for im in images]
            formatted_targets = []

            for t in targets:
                if "boxes" in t and len(t["boxes"]) > 0:
                    boxes = t["boxes"].to(device)
                    labels = t.get("labels", torch.ones((boxes.shape[0],), dtype=torch.int64)).to(device)
                    formatted_targets.append({"boxes": boxes, "labels": labels}) 
                else:
                    formatted_targets.append({
                        "boxes": torch.zeros((0, 4), device=device),
                        "labels": torch.zeros((0,), dtype=torch.int64, device=device)
                    })
             
            overlay_images = []
            overlay_targets = []

            for idx, (im, t) in enumerate(zip(images, formatted_targets)): 
                if random.random() > 0.6 and len(images) > 1:
                    other_idx = random.choice([x for x in range(len(images)) if x != idx])
                    im2 = images[other_idx]
                    t2 = formatted_targets[other_idx]
 
                    new_im = torch.maximum(im, im2)
                    new_boxes = torch.cat([t["boxes"], t2["boxes"]], dim=0)
                    new_labels = torch.cat([t["labels"], t2["labels"]], dim=0)

                    overlay_images.append(new_im)
                    overlay_targets.append({"boxes": new_boxes, "labels": new_labels})
                else:
                    overlay_images.append(im)
                    overlay_targets.append(t)
 
            if random.random() > 0.3 and len(overlay_images) >= 4:
                aug_images, aug_targets = apply_mosaic_augmentation(overlay_images, overlay_targets)
            else:
                aug_images, aug_targets = overlay_images, overlay_targets

            optimizer.zero_grad() 

            loss_dict = model(aug_images, aug_targets)
            full_loss = sum(loss for loss in loss_dict.values())
            
            full_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            
            epoch_loss += full_loss.item()
        
        scheduler.step()
        print(f"Epoch {epoch+1}/{max_epochs} - Loss: {epoch_loss/len(train_dataloader):.4f} - LR: {optimizer.param_groups[0]['lr']:.6f}")

    print("Training finished. Preparing model for evaluation...")
    model.eval().to("cpu")
    return model