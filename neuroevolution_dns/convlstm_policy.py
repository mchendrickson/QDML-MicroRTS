import torch
from conv_lstm import ConvLSTMCell

# (slightly out of date) Final architecture:
# IN: [action_mask: (h * w, 78)?]  (h, w, 29),   [H_t-1, C_t-1: (h/2, w/2, 16)]
#            |                       ↓                      |
#            |                  Conv2d 3x3                  |
#            |                       ↓                      |
#            |                     ReLU                     |
#            |                       ↓                      |
#            |         ┌--SKIP--(h, w, 16)                  |
#            |         |             ↓                      |
#            |         |        MaxPool2d 2x2               |
#            |         |             ↓                      |
#            |         |        (h/2, w/2, 16)              | 
#            |         |             ↓                      |
#            |         |          ConvLSTM <----------------┚
#            |         |             ↓  ┖----------------------> (h/2, w/2, 16)
#            |         |        (h/2, w/2, 16)                         | 
#            |         |             ↓                                 |
#            |         |        interpolate                            | 
#            |         |             ↓                                 |
#            |         |        (h, w, 16)                             | 
#            |         |             ↓                                 |
#            |         └----------> Cat                                |
#            |                       ↓                                 |
#            |                  (h, w, 32)                             | 
#            |                       ↓                                 |
#            |                  Conv2d 3x3                             | 
#            |                       ↓                                 |
#            |                  (h, w, 16)                             | 
#            |                       ↓                                 |
#            |                  Conv2d 1x1                             | 
#            |                       ↓                                 |
#            |                  split [6, 4, 4, 4, 4, 7, 49]           | 
#            |                       ↓                                 |
#            |                  [logits: (h, w, 6), (h, w, 4),         | 
#            |                   (h, w, 4), (h, w, 4), (h, w, 4),      | 
#            |                   (h, w, 7), (h, w, 49)]                |
#            |                       ↓                                 |
#            └----------------> Apply action mask to                   | 
#                               each of these logits                   | 
#                                    ↓                                 |
#                               [same logits dims]                     | 
#                                    ↓                                 |
#                               argmax each logits                     | 
#                                    ↓                                 ↓
# OUTPUT:                        (h * w * 7,)                         [H_t, C_t]
class ConvLSTMPolicy(torch.nn.Module):
    def __init__(self, input_dim=29, hidden_dim=16, kernel_size=3, num_layers=1,
                                              batch_first=True, bias=True, return_all_layers=False):
        super(ConvLSTMPolicy, self).__init__()
        
        self.conv_lstm = ConvLSTMCell(input_dim=hidden_dim, hidden_dim=hidden_dim, kernel_size=kernel_size, bias=bias)
        
        self.conv1 = torch.nn.Conv2d(in_channels=input_dim, out_channels=hidden_dim,
                                                                           kernel_size=3, padding=1)
        self.maxpool = torch.nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv2 = torch.nn.Conv2d(in_channels=2 * hidden_dim,
                                                  out_channels=hidden_dim, kernel_size=3, padding=1)
        # 78 = 6 + 4 + 4 + 4 + 4 + 7 + 49
        self.conv3 = torch.nn.Conv2d(in_channels=hidden_dim, out_channels=78, kernel_size=1)
        
    def forward(self,
                x: torch.Tensor,
                mask: torch.Tensor,
                h_c_prev: tuple[torch.Tensor, torch.Tensor] | None = None
                                        ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        # Learn spatial features, save them for use in skip connection
        conv1_out = torch.relu(self.conv1(x))  # shape: (batch, hidden_dim, h, w)
        
        # Shrink spatial dimensions for LSTM
        pooled = self.maxpool(conv1_out)  # shape: (batch, hidden_dim, h/2, w/2)
        
        if h_c_prev is None or h_c_prev[0].shape != pooled.shape:
            h_c_prev = (
                torch.zeros_like(pooled),
                torch.zeros_like(pooled),
            )
            
        # Process temporal features. shape: (batch, hidden_dim, h/2, w/2)      
        h_next, c_next = self.conv_lstm(pooled, h_c_prev)
        conv_lstm_out = h_next
        
        # Upsample to original spatial dimensions. shape: (batch, hidden_dim, h, w)
        upsampled = torch.nn.functional.interpolate(conv_lstm_out,
                                                          size=conv1_out.shape[-2:], mode='nearest')
        
        # Process skip connection to restore fine-grained spatial features.
        skip_out = torch.cat([upsampled, conv1_out], dim=1) # shape: (batch, hidden_dim + hidden_dim, h, w)
        conv2_out = torch.relu(self.conv2(skip_out))  # shape: (batch, hidden_dim, h, w)
        
        # Final convolution to get logits for each action component. shape: (batch, 78, h, w)
        logits = self.conv3(conv2_out)
        
        # Apply the mask to the logitss
        sizes = [6, 4, 4, 4, 4, 7, 49]
        logit_parts = torch.split(logits, sizes, dim=1)  # Split along the channel dimension
        mask_parts = torch.split(mask, sizes, dim=1)  # Split the mask similarly
        actions = []
        for component_logits, component_mask in zip(logit_parts, mask_parts):
            masked_logits = component_logits.masked_fill(
                ~component_mask,
                torch.finfo(component_logits.dtype).min,
            )
            actions.append(masked_logits.argmax(dim=1)) # Deterministic action selection.
        actions = torch.stack(actions, dim=1)   # shape: (batch, 7, h, w)
            
        return actions, (h_next, c_next)