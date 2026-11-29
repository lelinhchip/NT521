from torch import nn
from transformers import AutoModel, RobertaConfig, RobertaModel
import torch

class Model(torch.nn.Module):
    def __init__(self, config, encoder=None):
        super(Model, self).__init__()
        self.splicingMethod = config.splicingMethod
        self.config = config
        if encoder is not None:
            self.bert = encoder
        elif config.no_pretrain:
            model_config = RobertaConfig.from_pretrained('bert-base-uncased')
            self.bert = RobertaModel(model_config.model_path)
        else:
            # Mô hình BERT tiền huấn luyện.
            self.bert = AutoModel.from_pretrained(config.model_path)

        if config.freeze_bert:
            for p in self.bert.parameters():
                p.requires_grad=False
        else:
            for param in self.bert.parameters():
                param.requires_grad = True  # Cho phép cập nhật tham số khi huấn luyện.
        # Mô hình LSTM.
        input_time = {'cat': 2, 'add': 1, 'sub': 1, 'mul': 1, 'mix': 5}
        self.lstm = nn.LSTM(input_size=config.input_size * input_time[self.splicingMethod], hidden_size=config.hidden_size, num_layers=config.num_layers, batch_first=True,
                            dropout=config.dropout, bias=True, bidirectional=True)
        self.lstm.flatten_parameters()
        # Dropout giúp hạn chế quá khớp.
        self.dropout = nn.Dropout(config.dropout)
        # Lớp tuyến tính kết nối đầy đủ: BiLSTM có hai chiều nên nhân 2.
        self.fc = nn.Linear(config.hidden_size * 2,
                            config.num_classes)  # Lớp phân loại tuyến tính: đầu vào có kích thước hidden_size * 2 của BiLSTM; đầu ra tương ứng số lớp theo cấu hình.

    def add(self, text1, text2):
        return torch.add(text1, text2)

    def subtraction(self, text1, text2):
        return torch.sub(text1, text2)

    def multiplication(self, text1, text2):
        return torch.mul(text1, text2)

    def cosion(self, text1, text2):
        return torch.cosine_similarity(text1, text2)

    def euclid(self, text1, text2):
        return torch.pairwise_distance(text1, text2)

    def cat_features(self, text1, text2):
        addition = self.add(text1, text2)
        subtract = self.subtraction(text1, text2)
        multiple = self.multiplication(text1, text2)
        cos = self.cosion(text1, text2).unsqueeze(1)
        eu = self.euclid(text1, text2).unsqueeze(1)

        fe = torch.cat((text1, text2, addition, subtract, multiple), dim=2)
        return fe

    def forward(self, input_ids_1, attention_mask_1, input_ids_2, attention_mask_2):

        # Đưa mã nguồn vào BERT để thu biểu diễn vector.
        output1 = self.bert(input_ids_1, attention_mask=attention_mask_1)[0]
        output2 = self.bert(input_ids_2, attention_mask=attention_mask_2)[0]

        # Kết hợp hai vector theo chế độ cấu hình, ví dụ [t1,t2,t1-t2,t1*t2].
        if self.splicingMethod == 'cat':
            output = torch.cat((output1, output2), dim=2)
        elif self.splicingMethod == 'add':
            output = self.add(output1, output2)
        elif self.splicingMethod == 'sub':
            output = self.subtraction(output1, output2)
        elif self.splicingMethod == 'mul':
            output = self.multiplication(output1, output2)
        elif self.splicingMethod == 'mix':
            output = self.cat_features(output1, output2)

        if self.config.no_lstm:
            out = output
        else:
            # Đưa biểu diễn vector vào LSTM.
            out, _ = self.lstm(output)

        # Dropout cho biểu diễn LSTM giữ nguyên kích thước tensor.
#        out = self.dropout(out)

        # Lớp kết nối đầy đủ.
        out = out[:, -1, :]  # Lấy đầu ra tại vị trí cuối chuỗi; LSTM tích lũy thông tin từ các vị trí trước.
        out = self.fc(out).squeeze(-1)

        return out
