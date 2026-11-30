"""Per-image class-balanced CE with High/Normal regression and Low consistency."""
import torch
import torch.nn.functional as F

LOSS_CONFIGURATION = {
    'ce_input': 'stack(1-sigmoid(logits), sigmoid(logits))',
    'pseudo_ce_reduction': 'per_image_foreground_mean_plus_background_mean',
    'pixel_weights': 'confidence_in_numerator; denominator_is_class_pixel_count',
    'High': 'CE + L1 + MSE + Lbg',
    'Normal': '0.5*CE + L1 + MSE + Lbg',
    'Low': '0.1*L1(prediction, detached_augmented_prediction) + Lbg',
    'batch_reduction': 'mean over actual batch samples',
}


def pixel_ce(logits, target):
    probability = logits.sigmoid()
    return F.cross_entropy(torch.stack((1-probability, probability), dim=1),
                           target.long(), reduction='none')


def per_sample_losses(logits, augmented_probability, pseudo, outer_background, pixel_weight, tier):
    probability = logits.sigmoid()
    ce = pixel_ce(logits, pseudo)
    background_ce = pixel_ce(logits, torch.zeros_like(pseudo))
    losses = []
    for i in range(logits.shape[0]):
        foreground = (pseudo[i] == 1).to(ce.dtype)
        background = (pseudo[i] == 0).to(ce.dtype)
        weighted = ce[i] * pixel_weight[i]
        supervised = ((weighted * foreground).sum() / foreground.sum().clamp_min(1)
                      + (weighted * background).sum() / background.sum().clamp_min(1))
        if tier[i] == 2:
            loss = supervised + F.l1_loss(probability[i], pseudo[i]) + F.mse_loss(probability[i], pseudo[i])
        elif tier[i] == 1:
            loss = 0.5 * supervised + F.l1_loss(probability[i], pseudo[i]) + F.mse_loss(probability[i], pseudo[i])
        elif tier[i] == 0:
            loss = 0.1 * F.l1_loss(probability[i], augmented_probability[i].detach())
        else:
            raise ValueError('Unknown quality tier')
        reliable = outer_background[i]
        loss = loss + (background_ce[i] * reliable).sum() / reliable.sum().clamp_min(1)
        losses.append(loss)
    return torch.stack(losses)
