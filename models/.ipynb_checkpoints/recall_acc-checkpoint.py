import torch


def precision_recall_fscore_support(y_true_list, y_pred_list, average=None,num_classes=2):
    """
    计算多分类任务的精确率、召回率、F1 分数和支持度，使用 PyTorch 张量运算，支持多个批次。

    :param y_true_list: 真实标签的 PyTorch 张量列表，每个张量代表一个批次
    :param y_pred_list: 预测标签的 PyTorch 张量列表，每个张量代表一个批次
    :param average: 平均方式，可选值为 None, 'micro', 'macro', 'weighted'
    :return: 精确率、召回率、F1 分数、支持度
    """
    # 合并所有批次的真实标签和预测标签
    y_true = y_true_list
    y_pred = y_pred_list

    # 获取所有类别

    y_tp=torch.cat([y_true, y_pred])
    # import pdb;pdb.set_trace()
    # if num_classes==2:
    #     # pass
        
    #     classes=torch.tensor([0,1]).to(y_tp)
    # else:
    # print(y_tp)
    # classes = torch.unique(y_tp)
    # classes=[0,1]
    classes = [ii for ii in range(0,3)]
    num_classes = len(classes)
    # import pdb;pdb.set_trace()

    # 初始化真正例(TP)、假正例(FP)、假反例(FN)和支持度
    tp = torch.zeros(num_classes, dtype=torch.float32, device=y_true.device)
    fp = torch.zeros(num_classes, dtype=torch.float32, device=y_true.device)
    fn = torch.zeros(num_classes, dtype=torch.float32, device=y_true.device)
    support = torch.zeros(num_classes, dtype=torch.float32, device=y_true.device)

    # 计算每个类别的 TP, FP, FN 和支持度
    for i, c in enumerate(classes):
        # 真正例：真实标签和预测标签都为当前类别
        tp[i] = torch.sum((y_true == c) & (y_pred == c))
        # 假正例：真实标签不为当前类别，但预测标签为当前类别
        fp[i] = torch.sum((y_true != c) & (y_pred == c))
        # 假反例：真实标签为当前类别，但预测标签不为当前类别
        fn[i] = torch.sum((y_true == c) & (y_pred != c))
        # 支持度：真实标签中当前类别的数量
        support[i] = torch.sum(y_true == c)

    # 计算每个类别的精确率、召回率和 F1 分数
    # 避免除零错误
    precision = torch.where((tp + fp) == 0, torch.tensor(0., device=y_true.device), tp / (tp + fp))
    recall = torch.where((tp + fn) == 0, torch.tensor(0., device=y_true.device), tp / (tp + fn))
    f1 = torch.where((precision + recall) == 0, torch.tensor(0., device=y_true.device),
                     2 * (precision * recall) / (precision + recall))

    if average is None:
        return precision, recall, f1, support
    elif average == 'micro':
        # 计算微平均
        micro_tp = torch.sum(tp)
        micro_fp = torch.sum(fp)
        micro_fn = torch.sum(fn)
        micro_precision = micro_tp / (micro_tp + micro_fp) if (micro_tp + micro_fp) != 0 else torch.tensor(0.,
                                                                                                           device=y_true.device)
        micro_recall = micro_tp / (micro_tp + micro_fn) if (micro_tp + micro_fn) != 0 else torch.tensor(0.,
                                                                                                       device=y_true.device)
        micro_f1 = 2 * (micro_precision * micro_recall) / (micro_precision + micro_recall) if (
                                                                                                     micro_precision + micro_recall) != 0 else torch.tensor(
            0., device=y_true.device)
        return micro_precision, micro_recall, micro_f1, torch.sum(support)
    elif average == 'macro':
        # 计算宏平均
        macro_precision = torch.mean(precision)
        macro_recall = torch.mean(recall)
        macro_f1 = 2 * (macro_precision * macro_recall) / (macro_precision + macro_recall) if (
                                                                                                     macro_precision + macro_recall) != 0 else torch.tensor(
            0., device=y_true.device)
        return macro_precision, macro_recall, macro_f1, torch.sum(support)
    elif average == 'weighted':
        # 计算加权平均
        total_support = torch.sum(support)
        weighted_precision = torch.sum(precision * support) / total_support if total_support != 0 else torch.tensor(0., device=y_true.device)
        weighted_recall = torch.sum(recall * support) / total_support if total_support != 0 else torch.tensor(0., device=y_true.device)
        weighted_f1 = 2 * (weighted_precision * weighted_recall) / (
                weighted_precision + weighted_recall) if (weighted_precision + weighted_recall) != 0 else torch.tensor(
            0., device=y_true.device)
        return weighted_precision, weighted_recall, weighted_f1, total_support
    else:
        raise ValueError("不支持的平均方式，请选择 None, 'micro', 'macro' 或 'weighted'。")
    

def precision_recall_fscore_support_single(y_true, y_pred, average=None):
    """
    计算多分类任务的精确率、召回率、F1 分数和支持度，使用 PyTorch 张量运算。

    :param y_true: 真实标签的 PyTorch 张量
    :param y_pred: 预测标签的 PyTorch 张量
    :param average: 平均方式，可选值为 None, 'micro', 'macro', 'weighted'
    :return: 精确率、召回率、F1 分数、支持度
    """
    # 获取所有类别
    # print(torch.cat([y_true, y_pred]))
    classes = torch.unique(torch.cat([y_true, y_pred]))
    num_classes = len(classes)

    # 初始化 TP, FP, FN
    tp = torch.zeros(num_classes, dtype=torch.float32, device=y_true.device)
    fp = torch.zeros(num_classes, dtype=torch.float32, device=y_true.device)
    fn = torch.zeros(num_classes, dtype=torch.float32, device=y_true.device)
    support = torch.zeros(num_classes, dtype=torch.float32, device=y_true.device)

    # 计算每个类别的 TP, FP, FN 和支持度
    for i, c in enumerate(classes):
        tp[i] = torch.sum((y_true == c) & (y_pred == c))
        fp[i] = torch.sum((y_true != c) & (y_pred == c))
        fn[i] = torch.sum((y_true == c) & (y_pred != c))
        support[i] = torch.sum(y_true == c)

    # 计算每个类别的精确率、召回率和 F1 分数
    precision = torch.where((tp + fp) == 0, torch.tensor(0., device=y_true.device), tp / (tp + fp))
    recall = torch.where((tp + fn) == 0, torch.tensor(0., device=y_true.device), tp / (tp + fn))
    f1 = torch.where((precision + recall) == 0, torch.tensor(0., device=y_true.device),
                     2 * (precision * recall) / (precision + recall))

    if average is None:
        return precision, recall, f1, support

    elif average == 'micro':
        micro_tp = torch.sum(tp)
        micro_fp = torch.sum(fp)
        micro_fn = torch.sum(fn)
        micro_precision = micro_tp / (micro_tp + micro_fp) if (micro_tp + micro_fp) != 0 else torch.tensor(0.,
                                                                                                           device=y_true.device)
        micro_recall = micro_tp / (micro_tp + micro_fn) if (micro_tp + micro_fn) != 0 else torch.tensor(0.,
                                                                                                       device=y_true.device)
        micro_f1 = 2 * (micro_precision * micro_recall) / (micro_precision + micro_recall) if (
                                                                                                     micro_precision + micro_recall) != 0 else torch.tensor(
            0., device=y_true.device)
        return micro_precision, micro_recall, micro_f1, torch.sum(support)

    elif average == 'macro':
        macro_precision = torch.mean(precision)
        macro_recall = torch.mean(recall)
        macro_f1 = 2 * (macro_precision * macro_recall) / (macro_precision + macro_recall) if (
                                                                                                     macro_precision + macro_recall) != 0 else torch.tensor(
            0., device=y_true.device)
        return macro_precision, macro_recall, macro_f1, torch.sum(support)

    elif average == 'weighted':
        weighted_precision = torch.sum(precision * support) / torch.sum(support) if torch.sum(
            support) != 0 else torch.tensor(0., device=y_true.device)
        weighted_recall = torch.sum(recall * support) / torch.sum(support) if torch.sum(
            support) != 0 else torch.tensor(0., device=y_true.device)
        weighted_f1 = 2 * (weighted_precision * weighted_recall) / (
                weighted_precision + weighted_recall) if (weighted_precision + weighted_recall) != 0 else torch.tensor(
            0., device=y_true.device)
        return weighted_precision, weighted_recall, weighted_f1, torch.sum(support)

    else:
        raise ValueError("不支持的平均方式，请选择 None, 'micro', 'macro' 或 'weighted'。")




def precision_recall_fscore_binary(y_true, y_pred, average='binary'):
    """
    计算精确率、召回率、F1 分数和支持度，使用 PyTorch 张量运算。

    :param y_true: 真实标签的 PyTorch 张量
    :param y_pred: 预测标签的 PyTorch 张量
    :param average: 平均方式，'binary' 用于二分类
    :return: 精确率、召回率、F1 分数、支持度
    """
    if average != 'binary':
        raise ValueError("目前仅支持二分类任务，average 参数请使用 'binary'。")

    # 计算真正例（TP）、假正例（FP）、假反例（FN）
    tp = torch.sum((y_true == 1) & (y_pred == 1)).float()
    fp = torch.sum((y_true == 0) & (y_pred == 1)).float()
    fn = torch.sum((y_true == 1) & (y_pred == 0)).float()

    # 计算精确率、召回率和 F1 分数
    precision = torch.where((tp + fp) == 0, torch.tensor(0., device=y_true.device), tp / (tp + fp))
    recall = torch.where((tp + fn) == 0, torch.tensor(0., device=y_true.device), tp / (tp + fn))
    f1 = torch.where((precision + recall) == 0, torch.tensor(0., device=y_true.device),
                     2 * (precision * recall) / (precision + recall))

    # 计算支持度
    support = torch.sum(y_true == 1).float()

    return precision, recall, f1, support