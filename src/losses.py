import torch
import torch.nn.functional as F


def contrastive_loss(image_features: torch.Tensor, 
                     text_features: torch.Tensor, 
                     temperature: float = 0.8) -> torch.Tensor:
    logits = image_features @ text_features.T
    logits /= temperature
    
    labels = torch.arange(image_features.size(0), device=image_features.device)
    
    loss = F.cross_entropy(logits, labels)
    
    return loss


def compute_pmcc_similarity(vectors_a: torch.Tensor, 
                            vectors_b: torch.Tensor) -> torch.Tensor:
    expanded_a = vectors_a.unsqueeze(1)
    expanded_b = vectors_b.unsqueeze(0)
    
    min_values = torch.minimum(expanded_a, expanded_b)
    similarity_matrix = min_values.sum(dim=2)
    
    return similarity_matrix


def compute_gaussian_mutual_information(sim_a: torch.Tensor, 
                                        sim_b: torch.Tensor, 
                                        eps: float = 1e-8) -> torch.Tensor:
    a = sim_a.flatten()
    b = sim_b.flatten()
    
    a_centered = a - a.mean()
    b_centered = b - b.mean()
    
    cov = torch.mean(a_centered * b_centered)
    var_a = torch.mean(a_centered ** 2)
    var_b = torch.mean(b_centered ** 2)
    
    rho = cov / (torch.sqrt(var_a * var_b) + eps)
    rho = torch.clamp(rho, -0.999999, 0.999999)
    
    mi = -0.5 * torch.log(1 - rho**2 + eps)
    
    return mi


def compute_mse_loss(predicted: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return torch.sum((predicted - target) ** 2) / target.numel()


class HardNegativeLoss(torch.nn.Module):
    def __init__(self, temperature=1.0,beta1=1.0, beta2 = 1.0, alpha=1):
        super(HardNegativeLoss, self).__init__()
        self.temperature = temperature
        self.beta1 = beta1
        self.beta2 = beta2
        self.alpha = alpha

    def forward(self, image_features, text_features,batch_size):
        image_features = F.normalize(image_features, p=2, dim=1)
        text_features = F.normalize(text_features, p=2, dim=1)

        logits_per_image = torch.matmul(image_features, text_features.t()) / self.temperature
        logits_per_text = logits_per_image.t()

        mask = torch.eye(logits_per_image.size(0), dtype=torch.bool)
        mask = mask.to(image_features.device)

        pos = torch.exp(logits_per_image*mask)

        N = batch_size - 1

        neg_mask = ~mask

        norm_term_img = torch.sum(torch.exp(logits_per_image*neg_mask),dim=-1)
        reweight_img = N * (torch.exp(self.beta1*logits_per_image*neg_mask))/norm_term_img
        norm_term_text = torch.sum(torch.exp(logits_per_text*neg_mask),dim=-1)
        reweight_text = N * (torch.exp(self.beta2*logits_per_text*neg_mask))/norm_term_text

        neg_img = reweight_img * torch.exp(logits_per_image*neg_mask)
        neg_text = reweight_text * torch.exp(logits_per_text*neg_mask)

        loss = -torch.log(pos / (pos*self.alpha + neg_img)) -torch.log(pos / (pos*self.alpha + neg_text))

        return loss.mean()
