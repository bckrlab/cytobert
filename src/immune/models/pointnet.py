"""
Implementation of Proposed CytoPointNet model (without t-nets) and multiple pooling schemes

"""
import warnings
warnings.filterwarnings("ignore")
import torch
import torch.nn as nn
import torch.nn.functional as F



# ============================================================================
# Point Net Backbone (main Architecture)
class PointNetBackbone(nn.Module):
    '''
    This is the main portion of Point Net before the classification and segmentation heads.
    The main function of this network is to obtain the local and global point features, 
    which can then be passed to each of the heads to perform either classification or
    segmentation. The forward pass through the backbone includes both T-nets and their 
    transformations, the shared MLPs, and the max pool layer to obtain the global features.

    The forward function either returns the global or combined (local and global features)
    along with the critical point index locations and the feature transformation matrix. The
    feature transformation matrix is used for a regularization term that will help it become
    orthogonal. (i.e. a rigid body transformation is an orthogonal transform and we would like
    to maintain orthogonality in high dimensional space). "An orthogonal transformations preserves
    the lengths of vectors and angles between them"
    ''' 
    def __init__(self, N, num_cells, pool, num_global_feats=1024, local_feat=True):
        ''' Initializers:
                num_points - number of points in point cloud
                num_global_feats - number of Global Features for the main 
                                   Max Pooling layer
                local_feat - if True, forward() returns the concatenation 
                             of the local and global features
            '''
        super(PointNetBackbone, self).__init__()
        self.pool = pool
        # if true concat local and global features
        self.num_points = num_cells
        self.num_global_feats = num_global_feats
        self.local_feat = local_feat

        # input dropout
        # self.input_dropout = nn.Dropout(p=0.075)
        self.marker_dropout = nn.Dropout2d(p=0.2)

        # shared MLP 1
        self.conv1 = nn.Conv1d(N, 64, kernel_size=1)
        self.conv2 = nn.Conv1d(64, 64, kernel_size=1)

        # shared MLP 2
        self.conv3 = nn.Conv1d(64, 64, kernel_size=1)
        self.conv4 = nn.Conv1d(64, 128, kernel_size=1)
        self.conv5 = nn.Conv1d(128, self.num_global_feats, kernel_size=1)
        
        # batch norms for both shared MLPs
        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(64)
        self.bn3 = nn.BatchNorm1d(64)
        self.bn4 = nn.BatchNorm1d(128)
        self.bn5 = nn.BatchNorm1d(self.num_global_feats)

        # max pool to get the global features
        #self.pool = nn.MaxPool1d(kernel_size=num_cells, return_indices=True)
        if self.pool == 'mean':
            self.pooling = nn.AdaptiveAvgPool1d(output_size=1)
        elif self.pool == 'max':
            self.pooling = nn.AdaptiveMaxPool1d(output_size=1, return_indices=True)
    
    def forward(self, x):

        # get batch size
        bs = x.shape[0]

        # pass through first shared MLP
        x = self.bn1(F.relu(self.conv1(x)))
        x = self.bn2(F.relu(self.conv2(x)))
        
        # store local point features for segmentation head
        local_features = x.clone()

        # pass through second MLP
        x = self.bn3(F.relu(self.conv3(x)))
        x = self.bn4(F.relu(self.conv4(x)))
        x = self.bn5(F.relu(self.conv5(x)))
        embeddings = x
        #print(f'embeddings shape: ', embeddings.shape)

        if self.pool == 'max':
            # get global feature vector and critical indexes
            global_features, critical_indices = self.pooling(x)
            critical_indices = critical_indices.view(bs, -1)

        elif self.pool == 'mean':
            global_features = self.pooling(x)
            critical_indices = None
        global_features = global_features.view(bs, -1)

        #print("Local: ", local_features.shape)
        #print("Global: ", global_features.shape)

        if self.local_feat:
            features = torch.cat((local_features, 
                                  global_features.unsqueeze(-1).repeat(1, 1, self.num_points)), 
                                  dim=1)

            return features, embeddings, critical_indices   #, A_feat

        else:
            return global_features, embeddings, critical_indices  #, A_feat


# ============================================================================
# Classification Head
class CytoPointNet(nn.Module):
    
    '''' Classification Head 
    Returns:
    x: probability for the input
    embeddings: pre-bottleneck embeddings
    fbi: sum of absolute values of features from pre-bottleneck, 
    crit_idxs: indices of max-pooling (only for max-pooling bottleneck)
    '''

    def __init__(self, N, num_cells, pool, num_classes, num_global_feats=1024, **kwargs):
        super(CytoPointNet, self).__init__()

        self.pool = pool
        # get the backbone (only need global features for classification)
        self.backbone = PointNetBackbone(N, num_cells, pool, num_global_feats, local_feat=False)

        # MLP for classification
        self.linear1 = nn.Linear(num_global_feats, 512)
        self.linear2 = nn.Linear(512, 256)
        self.linear3 = nn.Linear(256, num_classes)

        # batchnorm for the first 2 linear layers
        self.bn1 = nn.BatchNorm1d(512)
        self.bn2 = nn.BatchNorm1d(256)

        # Add dropout to the first 2 layers
        self.dropout = nn.Dropout(p=0.3)
        

    def forward(self, x, batch):

        # get global features
        x, embeddings, crit_idxs = self.backbone(x)

        x = self.bn1(F.relu(self.linear1(x)))
        x = self.bn2(F.relu(self.linear2(x)))
        # x = self.dropout(x)
        logits = self.linear3(x)  

        return logits
