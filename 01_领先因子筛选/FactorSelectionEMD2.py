from joblib import Parallel, delayed
import pandas as pd
import numpy as np
import math
import os
import re
import warnings
import matplotlib.pyplot as plt
from datetime import timedelta
from scipy.stats import pearsonr
from scipy.signal import argrelextrema, find_peaks

from sklearn.preprocessing import MinMaxScaler, StandardScaler

import plotly.graph_objects as go
from plotly.subplots import make_subplots


from PyEMD import EMD

from cif import cif

# 设置 pandas 显示格式
pd.set_option("display.float_format", "{:,.5f}".format)  # 禁用科学计数法

# 设置 matplotlib 中文字体显示
from matplotlib import rcParams

rcParams['font.sans-serif'] = ['SimHei']  # 黑体
rcParams['axes.unicode_minus'] = False    # 用于正常显示负号
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 忽略部分模块的 FutureWarning 警告
warnings.filterwarnings("ignore", category=FutureWarning, module="cif")
warnings.filterwarnings("ignore", category=FutureWarning, module="PyEmd")
warnings.filterwarnings("ignore", category=FutureWarning, module=r"PyEMD\.EMD")

'''

因子筛选步骤

- EMD方法
1. 对 目标序列 进行EMD分解，以达到去趋势目的
2. 对 因子序列 同样进行EMD分解，提取与 目标序列_EMD 对应的周期项
3. 对 因子序列_EMD 进行相关系数以及拐点匹配的检验，若匹配度高则保留，匹配度低则筛去

'''

# 周期估算
def freq_estimate(x):
    peaks, _ = find_peaks(x)
    troughs, _ = find_peaks(-x)
    num_extremes = len(peaks) + len(troughs)
    if num_extremes > 1:
        avg_period = len(x) / (num_extremes / 2)
    else:
        avg_period = float('inf')
    return {
        "极大值数": len(peaks),
        "极小值数": len(troughs),
        "极值总数": num_extremes,
        "平均周期": avg_period,
    }

# EMD分解
def emd_process(x):
    # 对x进行EMD分解
    emd = EMD()
    emd.emd(x.to_numpy())
    imfs, res = emd.get_imfs_and_residue()
    if imfs is None or imfs.shape[0] == 0:
        return None
    # 去除噪音，趋势项
    num_imfs = imfs.shape[0]
    cycle = np.zeros_like(imfs[0])
    if num_imfs > 1:
        cycle = np.sum(imfs[1:], axis=0)
        cycle = pd.Series(cycle.tolist())
        cycle.index = x.index
        return cycle
    else:
        print("IMF 数量少于 1")
        return None
    

# 根据目标序列emd分解自动选取对应周期， min_accept_cycle = int(avg_period) 
def emd_process_auto_select(x, min_accept_cycle, showplots=False):
    name = x.name if x.name is not None else '序列'
    if x.isna().any():
        x = x.dropna()
    emd = EMD()
    emd.emd(x.to_numpy())
    imfs, res = emd.get_imfs_and_residue()
    if imfs is None or imfs.shape[0] == 0:
        return None
    num_imfs = imfs.shape[0]
    # 找第一个平均周期 >= min_accept_cycle 的 IMF 索引
    start_idx = None
    for i in range(num_imfs):
        info = freq_estimate(imfs[i])
        if start_idx is None and info["平均周期"] >= min_accept_cycle:
            start_idx = i
    # 合成低频成分
    if start_idx is not None:
        cycle = np.sum(imfs[start_idx:], axis=0)
        cycle = pd.Series(cycle, index=x.index, name=x.name)
        info = freq_estimate(cycle)
        if showplots:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=cycle.index,
                                    y=cycle.values,
                                    name='EMD',
                                    yaxis="y1",
                                    line=dict(color='royalblue', width=2)))
            fig.add_trace(go.Scatter(x=x.index,
                                    y=x.values,
                                    name=x.name,
                                    yaxis="y2",
                                    line=dict(color='firebrick', width=2)))
            fig.update_layout(
                title=dict(text=f'{name} 的 EMD 与 原始 对比图', font=dict(size=16)),
                xaxis=dict(title="时间"),
                yaxis=dict(
                    title="EMD",
                    color="royalblue"
                ),
                yaxis2=dict(
                    title=x.name,
                    color="firebrick",
                    overlaying="y",
                    side="right"
                ),
                height=300,
                width=1000,
                legend=dict(orientation="h",yanchor="bottom",y=1.02,xanchor="right",x=1),
                template="plotly_white",
                hovermode='x',
                hoverlabel=dict(
                bgcolor='white',
                font_size=12,
                font_family='Microsoft YaHei'
                )
            )
            fig.show()
        return cycle
    else:
        return None

# 时差相关系数
def Shift_Corr(Data1, Data2, ShiftRange=range(-20, 21), Method='pearson', ShowFig=False):
    '''
    :param Data1: 数据1（DataFrame格式）
    :param Data2: 数据2（DataFrame格式，被移动，Shift负期数可以理解为，数据1对数据2的领先，如Shift -5相关性最强，则数据1领先数据2 5期）
    :param ShiftRange: 回测移动期数范围
    :param Method:  相关系数计算方法 ①’Pearson‘-普通IC；②’Spearman‘-RankIC
    :param ShowFig: 是否要显示相关性序列图
    :return: Data1 和 Data2 前后滞后的相关性序列
    '''

    Corr_Series = pd.DataFrame(index=ShiftRange, columns=['Corr'])

    for _ in ShiftRange:
        Shift_Matrix = pd.concat([Data1, Data2], axis=1).dropna(axis=0)
        Shift_Matrix.columns = ['Data1', 'Data2']
        Shift_Matrix.sort_index(ascending=True, inplace=True)

        Shift_Matrix['Data2'] = Shift_Matrix['Data2'].shift(_)
        Shift_Matrix.dropna(axis=0,inplace=True)
        Corr_Series.loc[_, 'Corr'] = Shift_Matrix['Data1'].corr(Shift_Matrix['Data2'], method=Method)

    LeadingTerm = Corr_Series.index[np.argmax(Corr_Series)]

    if ShowFig:
        plt.plot(Corr_Series)
        plt.title('Corr')

        plt.show()

    return Corr_Series, LeadingTerm

# 识别时间序列拐点
def Detect_Tp_of_Time_Series(series: pd.Series, minimal_cycle_length=15, minimal_phase_length=5, log_file=None):
    """
    Bry-Boschan算法识别时间序列拐点

    Parameters:
    ------
    series: Series
        时间序列
    minimal_cycle_length: int
        一个周期最小持续长度要求
    minimal_phase_length: int
        一个波峰或者波谷的最小长度要求
    log_file: str
        日志文件名称

    Returns:
    -------
    indicator: series
        拐点标志，1代表顶点，-1代表底点，0代表其它
    """
    df = series.to_frame()

    if isinstance(log_file, str):
        log_file = open(log_file, 'w')

    # a) Looking for local minimal/maximal
    col_ind_local = cif.getLocalExtremes(df, showPlots=False)

    # b) Check the turning points alterations
    col_ind_neigh = cif.checkNeighbourhood(df=df, indicator=col_ind_local,printDetails = False, showPlots=False, saveLogs=log_file)
    col_ind_alter = cif.checkAlterations(df=df, indicator=col_ind_neigh, printDetails = False,keepFirst=False, showPlots=False, saveLogs=log_file)

    # c) Check minimal lenth of cycles
    col_ind_cyclelength = cif.checkCycleLength(df=df, indicator=col_ind_alter, cycleLength=minimal_cycle_length,
                                               printDetails = False, showPlots=False, saveLogs=log_file)

    # d) Check the turning points alterations again
    col_ind_neigh_again = cif.checkNeighbourhood(df=df, indicator=col_ind_cyclelength, printDetails = False, showPlots=False, saveLogs=log_file)
    col_ind_alter_again = cif.checkAlterations(df=df, indicator=col_ind_neigh_again, keepFirst=False, printDetails = False, showPlots=False,
                                               saveLogs=log_file)

    # e) Check minimal length of phase
    col_ind_phaselength = cif.checkPhaseLength(df=df, indicator=col_ind_alter_again, keepFirst=False,
                                               phaseLength=minimal_phase_length, printDetails = False, showPlots=False,
                                               saveLogs=log_file)

    # f) Check the turning points alterations for the last time
    col_ind_neigh_last = cif.checkNeighbourhood(df=df, indicator=col_ind_phaselength, printDetails = False, showPlots=False, saveLogs=log_file)
    col_ind_turning_points = cif.checkAlterations(df=df, indicator=col_ind_neigh_last, keepFirst=False, printDetails = False, showPlots=False,
                                                  saveLogs=log_file)

    res = col_ind_turning_points[col_ind_turning_points.columns[0]]
    #print(res[res == 1])
    #print('======')
    #print(res[res== -1])
    
    return col_ind_turning_points[col_ind_turning_points.columns[0]]

def Match_Tp_of_Two_Series(series1=None, series2=None, indicator1=None, indicator2=None,
                           freq_scaler=30, minimal_cycle_length1=15, minimal_cycle_length2=15,
                           minimal_phase_length1=6, minimal_phase_length2=6, log_file=None,
                           look_back_cache=6, lookforward_cache=1, return_details=False):
    """两个序列的拐点匹配（支持向前或向后任一方向匹配；lookforward_cache=0 时禁用向后匹配）"""

    if isinstance(log_file, str):
        log_file = open(log_file, 'w')

    if series1 is not None:
        indicator1 = Detect_Tp_of_Time_Series(series1, minimal_cycle_length1, minimal_phase_length1, log_file)
    indicator1 = indicator1[indicator1 != 0.0]
    if series2 is not None:
        indicator2 = Detect_Tp_of_Time_Series(series2, minimal_cycle_length2, minimal_phase_length2, log_file)
    indicator2 = indicator2[indicator2 != 0.0]

    # 确保索引为时间戳格式
    indicator1.index = pd.to_datetime(indicator1.index)
    indicator2.index = pd.to_datetime(indicator2.index)
    
    # 目标序列 s1 的拐点中，早于指标序列 s2 最早的拐点时间 的 拐点个数
    no_data = len(indicator1[indicator1.index < indicator2.index.min()])
    
    leading_periods = []
    matched_periods_of_series1 = []
    matched_periods_of_series2 = []
    
    for dt1, tp1 in indicator1.iloc[no_data:].items():
        dt1 = pd.Timestamp(dt1)

        # 向前匹配
        forward_matches = np.where(indicator2.index <= dt1)[0]
        idx_forward = forward_matches[-1] if len(forward_matches) > 0 else None

        # 向后匹配（仅在允许时查找）
        if lookforward_cache > 0:
            dt1_forward_window = dt1 + pd.Timedelta(lookforward_cache * freq_scaler + 5, unit='D')
            backward_matches = np.where((indicator2.index >= dt1) & (indicator2.index <= dt1_forward_window))[0]
            idx_backward = backward_matches[0] if len(backward_matches) > 0 else None
        else:
            idx_backward = None

        matched_flag = False

        # 尝试向前匹配
        if idx_forward is not None:
            dt_forward = pd.Timestamp(indicator2.index[idx_forward])
            tp_forward = indicator2.iat[idx_forward]
            cond1 = (dt1 - dt_forward) / pd.Timedelta(1, 'D') <= look_back_cache * freq_scaler 
            if tp1 == tp_forward and cond1:
                matched_flag = True
                lastet_dt2 = dt_forward

        # 向后匹配（如果允许并且向前失败）
        if lookforward_cache > 0 and not matched_flag and idx_backward is not None:
            dt_backward = pd.Timestamp(indicator2.index[idx_backward])
            tp_backward = indicator2.iat[idx_backward]
            cond2 = (dt_backward - dt1) / pd.Timedelta(1, 'D') <= lookforward_cache * freq_scaler + 5
            if tp1 == tp_backward and cond2:
                matched_flag = True
                lastet_dt2 = dt_backward

        # 成功匹配
        if matched_flag:
            leading_periods.append(int((lastet_dt2 - dt1) / pd.Timedelta(1, 'D') / freq_scaler))
            matched_periods_of_series1.append(dt1)
            matched_periods_of_series2.append(lastet_dt2)

    matched_periods = pd.DataFrame(
        [matched_periods_of_series1, matched_periods_of_series2],
        index=[indicator1.name, indicator2.name]).T
    
    # 防止一个因子序列 s2 拐点匹配多个 目标序列 s1 拐点
    matched_periods.iloc[:,0] = pd.to_datetime(matched_periods.iloc[:,0])
    matched_periods.iloc[:,1] = pd.to_datetime(matched_periods.iloc[:,1])
    matched_periods = matched_periods.drop_duplicates(subset=matched_periods.columns[1],keep='first').reset_index(drop=True)
    
    # 匹配拐点个数
    matched = len(matched_periods)

    # 匹配率
    mached_ratio = matched / ((len(indicator1) - no_data) + 1e-10)
    # 指标序列拐点多余率: （因子序列拐点个数 - 匹配拐点个数）/ 因子序列拐点个数
    orangeredundant2_ratio = (len(indicator2) - matched) / (len(indicator2) + 1e-10)
    # 目标序列拐点多余率： （目标序列拐点个数 - 匹配拐点个数 - 无数据拐点个数）/ 目标序列拐点个数
    orangeredundant1_ratio = (len(indicator1) - matched - no_data) / (len(indicator1) + 1e-10)

    if leading_periods:
        # 拐点平均领先期数
        avg_leading_periods = np.mean(leading_periods)
        # 拐点领先期数标准差
        std_leading_periods = np.std(leading_periods)
    else:
        avg_leading_periods = np.nan
        std_leading_periods = np.nan

    result_dict = {
        '无数据拐点': no_data,
        '可匹配拐点': matched,
        '有效拐点总数': len(indicator1) - no_data,
        '匹配率': float(mached_ratio),

        '拐点平均领先期数': float(avg_leading_periods),
        '拐点领先期数标准差': float(std_leading_periods),

        '最大向前匹配期数':look_back_cache
    }


    if return_details:
        return result_dict, {'匹配时点': matched_periods}
    
    return result_dict, leading_periods

def Compare_Two_Series(series1, series2, ind1, ind2, save_plots=False, show_plots=False,
                        matched_periods=None):
    """
    使用 Plotly 可视化两个时间序列的拐点，并采用双坐标轴。
    """

    fig = go.Figure()

    # series1
    fig.add_trace(go.Scatter(x=series1.index, y=series1, mode='lines', name=series1.name,
                            line=dict(color='orangered'), yaxis='y1'))

    # series2
    fig.add_trace(go.Scatter(x=series2.index, y=series2, mode='lines', name=series2.name,
                            line=dict(color='cornflowerblue'), yaxis='y2'))

    # 拐点 - series1
    fig.add_trace(go.Scatter(x=series1.index[ind1 == 1], y=series1[ind1 == 1],
                            mode='markers', name='s1:峰',
                            marker=dict(symbol='triangle-up', size=8, color='orangered'), yaxis='y1'))
    fig.add_trace(go.Scatter(x=series1.index[ind1 == -1], y=series1[ind1 == -1],
                            mode='markers', name='s1:谷',
                            marker=dict(symbol='triangle-down', size=8, color='orangered'), yaxis='y1'))

    # 拐点 - series2
    fig.add_trace(go.Scatter(x=series2.index[ind2 == 1], y=series2[ind2 == 1],
                            mode='markers', name='s2:峰',
                            marker=dict(symbol='triangle-up', size=8, color='cornflowerblue'), yaxis='y2'))
    fig.add_trace(go.Scatter(x=series2.index[ind2 == -1], y=series2[ind2 == -1],
                            mode='markers', name='s2:谷',
                            marker=dict(symbol='triangle-down', size=8, color='cornflowerblue'), yaxis='y2'))

    if matched_periods is not None:
        for _, row in matched_periods.iterrows():
            dt1 = row[series1.name]
            dt2 = row[series2.name]

            if dt1 in series1.index and dt2 in series2.index:
                type1 = ind1.loc[dt1]
                type2 = ind2.loc[dt2]
                mkr1 = 'triangle-up' if type1 == 1 else 'triangle-down'
                color_matched_s1 = 'orangered'
                color_matched_s2 = 'cornflowerblue'

                # s1 点，保持为三角形，增加黑边框
                fig.add_trace(go.Scatter(x=[dt1], y=[series1.loc[dt1]], mode='markers', name='匹配点_s1',
                                        marker=dict(symbol=mkr1, size=12, color=color_matched_s1,
                                                    line=dict(color='black', width=2)),
                                        yaxis='y1', showlegend=False))

                # s2 点，向后匹配为圆圈，向前匹配为黑边三角形
                lagged = dt2 > dt1
                if lagged:
                    mkr2 = 'circle'
                    series2_marker = dict(symbol=mkr2, size=12, color=color_matched_s2,
                        line=dict(color='black', width=2))
                else:
                    mkr2 = 'triangle-up' if type2 == 1 else 'triangle-down'
                    series2_marker = dict(symbol=mkr2, size=12, color=color_matched_s2,
                        line=dict(color='black', width=2))

                fig.add_trace(go.Scatter(x=[dt2], y=[series2.loc[dt2]], mode='markers', name='匹配点_s2',
                                            marker=series2_marker, yaxis='y2', showlegend=False))

                # 匹配竖线
                fig.add_trace(go.Scatter(x=[dt1, dt1], y=[series1.min(), series1.max()],
                                            mode='lines', line=dict(dash='dash', color=color_matched_s1),
                                            showlegend=False, yaxis='y1'))
                fig.add_trace(go.Scatter(x=[dt2, dt2], y=[series2.min(), series2.max()],
                                            mode='lines', line=dict(dash='dash', color=color_matched_s2),
                                            showlegend=False, yaxis='y2'))

    fig.update_layout(
        title=f'{series1.name} 与 {series2.name} ',
        xaxis_title='时间',
        yaxis=dict(title=series1.name, side='left', showgrid=False),
        yaxis2=dict(title=series2.name, overlaying='y', side='right', showgrid=False),
        legend=dict(orientation="h",yanchor="bottom",y=1.02,xanchor="right",x=1),
        template='plotly_white'
    )

    if show_plots:
        fig.show()
    if save_plots:
        fig.write_image(save_plots)
# ===============================================
# EMD 方法
# ===============================================

def indicator_filteration_EMD(x, y, max_corr_lead=15, corr_fil_1=0.3, tnp_fil_1=0.3, 
                            min_cyc=15, min_phase=6, f=30, max_lag_accept_range = 1):
        
    # 确保 y 为 Series
    if isinstance(y, pd.DataFrame):
        if y.shape[1] == 1:
            y_series = y.iloc[:, 0]
        else:
            raise ValueError("y DataFrame 应只有一列数据")
    else:
        y_series = y


    # 第一步：对 y 进行 EMD 分解，提取周期项
    y_cycle = emd_process(y_series)
    if y_cycle is None:
        raise ValueError("y 的周期提取失败")
    
    avg_y_period = freq_estimate(y_cycle)['平均周期']
    avg_period_int_y = int(avg_y_period)
    # 获取 y 的拐点
    y_tp = Detect_Tp_of_Time_Series(y_cycle, minimal_cycle_length=min_cyc, minimal_phase_length=min_phase)
    # 各个指标的匹配结果
    results_1 = pd.DataFrame(columns=['相关系数', '相关系数领先期数', '拐点匹配率', '拐点平均领先期数','拐点领先期数标准差',
                                      '最大向前匹配期数'])
    # 有效指标
    valid_indicators = pd.DataFrame(columns=['相关系数', '相关系数领先期数', '拐点匹配率', '拐点平均领先期数','拐点领先期数标准差',
                                             '最大向前匹配期数'])

    # 对 因子序列 进行 EMD 分解， 提取对应 周期序列 的 周期项
    for indicator in x.columns:
        x_series = x[indicator]

        x_cycle = emd_process_auto_select(x_series, 
                                          min_accept_cycle= avg_period_int_y,
                                          showplots=False)

        if x_cycle is None:
            continue

        # 计算时差相关系数
        corr_series, leading_term = Shift_Corr(x_cycle, y_cycle, ShiftRange=range(-max_corr_lead, 3), Method='pearson', ShowFig=False)
        corr_max = corr_series['Corr'].max()
        corr_min = corr_series['Corr'].min()

        # 如果相关系数介于 -0.1 和 0.1 之间，则跳过该指标
        if max(abs(corr_max), abs(corr_min)) < 0.05:
            continue
        # 如果相关系数小于 -0.1，则对 x_series 进行反向处理，并更新指标名称
        if abs(corr_min) > abs(corr_max):
            
            x_series = -1 * x_series
            indicator_candidate = f"{indicator}_inverse"
            x_cycle = emd_process_auto_select(x_series, 
                                        min_accept_cycle= avg_period_int_y,
                                        showplots=False)
            if x_cycle is None:
                continue
            
            # 重新计算反向处理后的相关系数
            corr_series, leading_term = Shift_Corr(x_cycle, y_cycle, ShiftRange=range(-max_corr_lead, 3), Method='pearson', ShowFig=False)
            corr_max = corr_series['Corr'].max()
        else:
            indicator_candidate = indicator

        # 动态计算 lookforward_cache，根据 x 领先 y 的期数（取绝对值）+3，但最多为 12
        dynamic_lookforward_cache = min(abs(leading_term) + 3, max_corr_lead)

        # 计算拐点匹配
        indicator_tp = Detect_Tp_of_Time_Series(x_cycle, minimal_cycle_length=min_cyc, minimal_phase_length=min_phase)

        # 考虑indicator无拐点情况
        if indicator_tp.empty or (indicator_tp == 0).all():
            continue

        match_results, leading_periods_1 = Match_Tp_of_Two_Series(
            series1=y_cycle, 
            series2=x_cycle, 
            indicator1=y_tp, 
            indicator2=indicator_tp,
            freq_scaler=f, 
            minimal_cycle_length1=min_cyc, 
            minimal_cycle_length2=min_cyc,
            minimal_phase_length1=min_phase, 
            minimal_phase_length2=min_phase, 
            log_file=None, 
            look_back_cache=dynamic_lookforward_cache,
            lookforward_cache=max_lag_accept_range,
            return_details=True
        )

        # 保存结果
        valid_ind_name = f"{indicator_candidate}_emd"
        results_1.loc[valid_ind_name, '相关系数'] = corr_max
        results_1.loc[valid_ind_name, '相关系数领先期数'] = leading_term
        results_1.loc[valid_ind_name, '拐点匹配率'] = match_results['匹配率']

        results_1.loc[valid_ind_name, '拐点平均领先期数'] = match_results['拐点平均领先期数']
        results_1.loc[valid_ind_name, '拐点领先期数标准差'] = match_results['拐点领先期数标准差']

        results_1.loc[valid_ind_name, '最大向前匹配期数'] = match_results['最大向前匹配期数']

        # 判断是否满足条件
        if (corr_max >= corr_fil_1 and leading_term <= 1.5) or (np.round(match_results['匹配率'],4) >= tnp_fil_1 and match_results['拐点平均领先期数'] <= 1.5):
            valid_indicators.loc[valid_ind_name] = results_1.loc[valid_ind_name]

    return valid_indicators, x_cycle, y_cycle




class FactorProcessor:
    def __init__(self, factor, coal_index_EURUSD_m, max_corr_lead=15, corr_fil_1=0.3, tnp_fil_1=0.3, 
                 min_cyc=5, min_phase=2, f=30, max_lag_accept_range=1, n_jobs=-1):
        """
        初始化因子处理类

        :param factor: 包含多个因子的 DataFrame，每一列为一个因子
        :param coal_index_EURUSD_m: 煤炭指数数据
        :param max_corr_lead: 因子最大可能领先期数
        :param corr_fil_1: 皮尔森相关系数筛选阈值
        :param tnp_fil_1: 拐点匹配度筛选阈值
        :param min_cyc: 最小周期长度
        :param min_phase: 最小相位长度
        :param f: 数据的频率，假设为每月一次
        :param max_lag_accept_range: 最大可接受的滞后期数
        :param n_jobs: 并行计算的线程数，默认为 -1（使用所有可用的核心）
        """
        self.factor = factor
        self.coal_index_EURUSD_m = coal_index_EURUSD_m
        self.max_corr_lead = max_corr_lead
        self.corr_fil_1 = corr_fil_1
        self.tnp_fil_1 = tnp_fil_1
        self.min_cyc = min_cyc
        self.min_phase = min_phase
        self.f = f
        self.max_lag_accept_range = max_lag_accept_range
        self.n_jobs = n_jobs

    def process_column(self, i, col):
        """
        处理每一列因子，进行EMD分析和拐点匹配
        """
        try:
            # 处理每一列的数据
            m = self.factor[col].dropna().index[0]
            n = self.factor[col].dropna().index[-1]
            
            matched_ = self.coal_index_EURUSD_m[m:n]

            valid_indicator_1, x_cycle, _ = indicator_filteration_EMD(
                self.factor[col].dropna().to_frame(),
                matched_,  # 用与因子对应的目标指数
                max_corr_lead=self.max_corr_lead,  # 因子最大可能领先期数
                corr_fil_1=self.corr_fil_1,  # 皮尔森相关系数
                tnp_fil_1=self.tnp_fil_1,  # 拐点匹配度
                min_cyc=self.min_cyc,  # 最小周期长度
                min_phase=self.min_phase,  # 最小相位长度
                f=self.f,  # 月频数据
                max_lag_accept_range=self.max_lag_accept_range  # 最大可接受的拐点滞后期数
            )
            
            return valid_indicator_1, x_cycle
        
        except Exception as e:
            print(f"Error processing column {col} at index {i}: {e}")
            return pd.DataFrame(), pd.DataFrame()  # 返回空的结果以避免中断并行处理

    def process_all_columns(self):
        """
        使用并行处理所有因子列
        """
        result = Parallel(n_jobs=self.n_jobs)(
            delayed(self.process_column)(i, col) 
            for i, col in enumerate(self.factor.columns)  # 可以根据需要选择部分因子列
        )

        # 组合结果
        valid_list_1 = [r[0] for r in result]
        
        ind_emd_list_raw = [r[1] for r in result]
            # 清洗并统一格式
        ind_emd_list = []
        for obj in ind_emd_list_raw:
            if obj is None:
                continue
            if isinstance(obj, pd.DataFrame) and (obj.empty or obj.shape[0] == 0 or obj.shape[1] == 0):
                continue
            if isinstance(obj, pd.Series) and obj.empty:
                continue

            if isinstance(obj, pd.Series):
                ind_emd_list.append(obj.to_frame())
            elif isinstance(obj, pd.DataFrame):
                ind_emd_list.append(obj)
            else:
                print("跳过类型不合法的对象:", type(obj))

        # 拼接前检查
        if not ind_emd_list:
            raise ValueError("ind_emd_list 中无有效对象，无法拼接")
        # 合并结果
        valid_all_1 = pd.concat(valid_list_1, axis=0)
        ind_emd = pd.concat(ind_emd_list, axis=1)
        ind_emd.index = pd.to_datetime(ind_emd.index)

        return valid_all_1, ind_emd


'''
输入数据：

1. 领先因子相关数据：

| 因子   | 相关系数 | 相关系数领先期数 | 拐点匹配率 | 指标序列拐点多余率 | 目标序列拐点多余率 | 平均领先期数 |
|--------|----------|------------------|-------------|----------------------|----------------------|----------------|
| 因子1 |          |                  |             |                      |                      |                |
| 因子2 |          |                  |             |                      |                      |                |
| 因子3 |          |                  |             |                      |                      |                |

注意：
因子可能含有 _emd 或者 _inverse 或者 两个后缀都有的情况

2. 未处理过因子数据：

|          | 因子1 | 因子2 | 因子3 | 因子4 | 因子5 | 因子6 |
|--------------|--------|--------|--------|--------|--------|--------|
| 时间1 |        |        |        |        |        |        |
| 时间2 |        |        |        |        |        |        |
| 时间3 |        |        |        |        |        |        |

注意：index时间间隔应相同

'''
epsilon = 1e-10
# -----------------------------------------
# 1. 将因子数据minmax处理
# -----------------------------------------

def minmax_scale_df(df: pd.DataFrame, train_ratio: float = 0.75) -> pd.DataFrame:
    split_index = int(len(df) * train_ratio)
    train_df = df.iloc[:split_index]
    test_df = df.iloc[split_index:]

    scaler = MinMaxScaler()
    scaler.fit(train_df)
    train_scaled = scaler.transform(train_df)
    test_scaled = scaler.transform(test_df)

    scaled_array = np.vstack([train_scaled, test_scaled])
    return pd.DataFrame(scaled_array, index=df.index, columns=df.columns)

# -----------------------------------------
# 2. 根据相关系数，拐点匹配率计算权重(静态权重)
# -----------------------------------------

def compute_weights_by_features(df: pd.DataFrame, 
                                 feature_cols: list,
                                 weights: list,
                                 factor_col: str = '因子') -> pd.DataFrame:
    """
    使用指定特征列按权重组合打分，生成归一化因子权重
    """
    assert len(feature_cols) == len(weights)
    scaler = MinMaxScaler()
    normalized = scaler.fit_transform(df[feature_cols])
    score = sum(w * normalized[:, i] for i, w in enumerate(weights))
    df = df.copy()
    df['综合得分'] = score
    df['权重'] = df['综合得分'] / df['综合得分'].sum()
    weight = df.sort_values('权重', ascending=False).reset_index(drop=True)
    return weight[[factor_col, '权重']]

# -----------------------------------------
# 3. 时间动态因子权重映射
# -----------------------------------------

def compute_time_weighted_factors(df: pd.DataFrame, weight: pd.DataFrame, factor_col: str = '因子') -> pd.DataFrame:
    """
    构建时间点动态因子权重：在每个时间点，仅考虑值非-1的因子，按其静态权重重新归一化。
    """
    # 静态权重映射
    static_weights = weight.set_index(factor_col)['权重'].to_dict()

    # 检查哪些因子不在权重中
    missing_factors = [col for col in df.columns if col not in static_weights]
    if missing_factors:
        print("以下列未在权重表中定义，需检查：", missing_factors)
    
    # 只保留有权重的列
    valid_factors = [col for col in df.columns if col in static_weights]
    df = df[valid_factors]

    time_weights = pd.DataFrame(0.0, index=df.index, columns=df.columns)

    for timestamp, row in df.iterrows():
        # 当前时点值非为-1的因子
        available_factors = row[row != -1].index.tolist()

        if not available_factors:
            continue  # 所有数据缺失，跳过

        sub_weights = {f: static_weights[f] for f in available_factors}
        total = sum(sub_weights.values()) + epsilon
        normalized = {f: w / total for f, w in sub_weights.items()}

        for f, w in normalized.items():
            time_weights.at[timestamp, f] = w

    return time_weights

# -----------------------------------------
# 4. EMD分解
# -----------------------------------------

def emd_process(x):

    if x.isna().any():
        name = x.name if x.name is not None else '该序列'
        x = x.dropna()

    # 对y进行EMD分解
    emd = EMD()
    emd.emd(x.to_numpy())
    imfs, res = emd.get_imfs_and_residue()

    if imfs is None or imfs.shape[0] == 0:
        return None

    # 去除噪音，趋势项
    num_imfs = imfs.shape[0]
    cycle = np.zeros_like(imfs[0])

    if num_imfs > 1:
        cycle = np.sum(imfs[1:], axis=0)
        cycle = pd.Series(cycle.tolist())
        cycle.index = x.index
        return cycle
    else:
        return None

# -----------------------------------------
# 5. 平移
# -----------------------------------------

def shift_factors_by_leading_periods(
    df: pd.DataFrame,
    factor_info: pd.DataFrame,  # 包含“因子”和“相关系数领先期数”
    freq_type: str = 'auto',    # 支持 'D', 'W', 'ME', 'Y' 或 'custom'
    custom_days_per_period: int = None,  # freq_type='custom' 时需设置
    time_col: str = '因子',
    period_col: str = '相关系数领先期数'
) -> pd.DataFrame:
    """
    根据频率和领先期数对每个因子进行时间偏移，自动保留未来 index 避免数据丢失。
    """
    df_ = df.copy()
    df_.index = pd.to_datetime(df_.index)
    
    actual_gaps = df_.index.to_series().diff().dropna().dt.days

    if freq_type in ['D', 'W', 'M', 'Y']:
        freq_map = {
            'D': 'D',
            'W': 'W',
            'M': 'M',
            'Y': 'Y'
        }
        use_freq = freq_map[freq_type]

        inferred_freq = pd.infer_freq(df_.index)
        # if inferred_freq is None or not inferred_freq.startswith(freq_type[0]):
        #     print(f"警告：index 似乎不是规则的 {freq_type} 频率（inferred: {inferred_freq}）")

    elif freq_type == 'custom':
        if custom_days_per_period is None:
            raise ValueError("自定义频率需要提供 custom_days_per_period")
        if not all(abs(gap - custom_days_per_period) <= 1 for gap in actual_gaps):
            raise ValueError(f"index 不是严格的自定义等间隔（每 {custom_days_per_period} 天）")
    else:
        raise ValueError("freq_type 必须为 'D', 'W', 'M', 'Y' 或 'custom'")

    shifted_list = []

    # 计算最大位移期数（用于未来 index 扩展）
    max_lead_period = max([round(-row[period_col]) for _, row in factor_info.iterrows()])

    for _, row in factor_info.iterrows():
        name = row[time_col]
        lead_periods = round(-row[period_col])

        if freq_type == 'custom':
            shift_days = int(lead_periods * custom_days_per_period)
            shifted = df_[name].shift(freq=timedelta(days=shift_days))
        else:
            shifted = df_[name].shift(lead_periods, freq=use_freq)

        shifted.name = name
        shifted_list.append(shifted)
    
    # 拼接所有平移后的序列
    shifted_df = pd.concat(shifted_list, axis=1)

    # 自动扩展 index，保留未来数据
    if freq_type == 'custom':
        extended_index = pd.date_range(
            start=df_.index[0],
            end=df_.index[-1] + timedelta(days=max_lead_period * custom_days_per_period),
            freq=f'{custom_days_per_period}D'
        )
    else:
        extended_index = pd.date_range(
            start=df_.index[0],
            periods=len(df_) + max_lead_period,
            freq=use_freq
        )

    # 对齐新的 index，确保完整性
    shifted_df = shifted_df.reindex(extended_index).fillna(-1)
    return shifted_df

# -----------------------------------------
# 6. 平移相关系数
# -----------------------------------------

def Shift_Corr(Data1, Data2, ShiftRange=range(-12, 13), Method='pearson', ShowFig=False):
    '''
    :param Data1: 数据1（DataFrame格式）
    :param Data2: 数据2（DataFrame格式，被移动，Shift负期数可以理解为，数据1对数据2的领先，如Shift -5相关性最强，则数据1领先数据2 5期）
    :param ShiftRange: 回测移动期数范围
    :param Method:  相关系数计算方法 ①’Pearson‘-普通IC；②’Spearman‘-RankIC
    :param ShowFig: 是否要显示相关性序列图
    :return: Data1 和 Data2 前后滞后的相关性序列
    '''

    Corr_Series = pd.DataFrame(index=ShiftRange, columns=['Corr'])

    for _ in ShiftRange:
        Shift_Matrix = pd.concat([Data1, Data2], axis=1).dropna(axis=0)
        Shift_Matrix.columns = ['Data1', 'Data2']
        Shift_Matrix.sort_index(ascending=True, inplace=True)

        Shift_Matrix['Data2'] = Shift_Matrix['Data2'].shift(_)
        Shift_Matrix.dropna(axis=0,inplace=True)
        Corr_Series.loc[_, 'Corr'] = Shift_Matrix['Data1'].corr(Shift_Matrix['Data2'], method=Method)

    LeadingTerm = Corr_Series.index[np.argmax(Corr_Series)]

    if ShowFig:
        plt.plot(Corr_Series)
        plt.title('Corr')

        plt.show()

    return Corr_Series, LeadingTerm

# -----------------------------------------
# 7. 滚动计算相关系数
# -----------------------------------------

def rolling_compute_weights(df1: pd.DataFrame,
                             df2: pd.DataFrame,
                             rolling_window: int) -> pd.DataFrame:
    '''
    根据近n年指定特征列按权重组合打分, 生成归一化因子权重
    df1: 多个因子列（已经平移过，可能包含NaN）
    df2: 目标序列
    rolling_window: 滚动窗口期数
    返回: 每期各因子的归一化权重
    '''

    # 确保索引对齐
    df_1 = df1.copy()
    df_2 = df2.copy()
    df_1 = df_1.loc[df_2.index]

    # 存储每期的各因子相关系数
    result_list = []
    time_index = []

    for end_index in range(rolling_window, len(df_1)+1):
        start_index = end_index - rolling_window
        time = df_1.index[end_index - 1]

        corr_dict = {}
        for col in df_1.columns:
            df_1_window = df_1[col].iloc[start_index:end_index]
            df_2_window = df_2.iloc[start_index:end_index]
            df_merge = pd.concat([df_1_window, df_2_window], axis=1)

            # 计算相关性（有效值不足则为NaN）
            if df_merge.dropna().shape[0] < 2:
                pearson_corr = np.nan
            else:
                pearson_corr = df_merge.corr().iloc[0, 1]

            corr_dict[col] = pearson_corr

        result_list.append(corr_dict)
        time_index.append(time)

    df_corr = pd.DataFrame(result_list, index=time_index)
    # 按行归一化权重
    df_weight = df_corr.abs().div(df_corr.abs().sum(axis=1), axis=0)

    return df_weight

# -----------------------------------------
# 8. 主流程
# -----------------------------------------

def ind_composition(origin_indicator, valid_indicator, target_series,
                    minmax_ratio=0.75, weight=[1, 0],
                    freq: str = 'auto',
                    custom_period: int = None,
                    shift_col='相关系数领先期数',
                    rolling=True,
                    rolling_window=12,
                    show_EMD_plot=False,
                    show_origin_plot=False):

    # 对目标序列做 EMD 分解
    target_emd = emd_process(target_series)
    if target_emd is None:
        raise ValueError("目标序列周期提取失败")
    
    avg_target_emd = freq_estimate(target_emd)['平均周期']
    if np.isfinite(avg_target_emd):
        avg_target_emd_int = int(avg_target_emd)
    else:
        avg_period_int = None
    
    target_emd.index = pd.to_datetime(target_emd.index)

    # 1. 查找所需因子（包括 _emd 和 _inverse 组合）
    ind_name = valid_indicator['因子'].astype(str).str.replace(r'(_inverse)?(_emd)?$', '', regex=True)
    ind_name = ind_name.dropna().unique().tolist()
    processed_factors = {}

    for name in ind_name:
        full_names = valid_indicator['因子'][valid_indicator['因子'].str.startswith(name)]
        for full_name in full_names:
            factor_data = origin_indicator[name]
            if '_inverse' in full_name:
                factor_data = -1 * factor_data
            if '_emd' in full_name:
                factor_data = emd_process_auto_select(factor_data, avg_target_emd_int+3, showplots= False)
            processed_factors[full_name] = factor_data

    ind = pd.concat(processed_factors.values(), axis=1)
    ind.columns = processed_factors.keys()

    # 2. minmax 归一化
    ind_minmax = minmax_scale_df(ind, train_ratio=minmax_ratio)
    

    # 3. 静态得分与权重
    weight_1 = compute_weights_by_features(
        valid_indicator,
        feature_cols=['相关系数', '拐点匹配率'],
        weights=weight,
        factor_col='因子'
    )

    # 4. 根据领先期数进行平移
    shifted_ind = shift_factors_by_leading_periods(
        df=ind_minmax,
        factor_info=valid_indicator,
        freq_type=freq,
        custom_days_per_period=custom_period,
        time_col='因子',
        period_col=shift_col
    )
    
    
    # 5. 构建时间权重
    # 第一步：先做静态时间权重（完整时间索引）
    time_weights = compute_time_weighted_factors(
    shifted_ind,
    weight=weight_1,
    factor_col='因子'
    )

    if rolling:
        # 替换 -1 为 NaN，避免影响相关性
        shifted_ind.replace(-1, np.nan, inplace=True)

        # 静态因子得分
        static_weight_map = weight_1.set_index('因子')['权重'].to_dict()

        # 滚动相关性
        df_corr = rolling_compute_weights(
        df1=shifted_ind,
        df2=target_emd,
        rolling_window=rolling_window
        )

        # 加权（融合静态质量得分）
        df_corr_weighted = df_corr.multiply(
        pd.Series(static_weight_map).reindex(df_corr.columns),
        axis=1
        )

        # 归一化滚动权重
        time_weights_rolling = df_corr_weighted.div(df_corr_weighted.sum(axis=1), axis=0)

        # 只更新 time_weights 中匹配时间点的部分
        time_weights.update(time_weights_rolling)


    else:
        time_weights = compute_time_weighted_factors(
            shifted_ind,
            weight=weight_1,
            factor_col='因子'
        )

    # 6. 合成因子
    #print(shifted_ind)
    #print('======')
    #print(time_weights)
    composed_factor = (shifted_ind * time_weights).sum(axis=1)
    composed_factor.name = '组合因子'

    aligned = pd.concat([composed_factor, target_emd], axis=1).dropna()
    pearson_corr = aligned.corr().iloc[0, 1]

    # 可视化 EMD 对比
    if show_EMD_plot:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=composed_factor.index, y=composed_factor.values,
                                 name='合成指数', yaxis="y1", line=dict(color='royalblue')))
        fig.add_trace(go.Scatter(x=target_emd.index, y=target_emd.values,
                                 name='目标序列（EMD）', yaxis="y2", line=dict(color='firebrick')))
        fig.update_layout(title='合成指数 vs 目标序列EMD',
                          xaxis=dict(title="时间"),
                          yaxis=dict(title="合成指数", color="royalblue"),
                          yaxis2=dict(title="目标EMD", color="firebrick", overlaying="y", side="right"),
                          legend=dict(orientation="h",yanchor="bottom",y=1.02,xanchor="right",x=1),
                          height=500, width=900,
                          hovermode='x unified')
        fig.show()

    if show_origin_plot:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=composed_factor.index, y=composed_factor.values,
                                name='合成指数', yaxis="y1", line=dict(color='royalblue')))
        fig.add_trace(go.Scatter(x=target_series.index, y=target_series.values,
                                name='目标序列', yaxis="y2", line=dict(color='firebrick')))
        fig.update_layout(title='合成指数 vs 目标序列',
                        xaxis=dict(title="时间"),
                        yaxis=dict(title="合成指数", color="royalblue"),
                        yaxis2=dict(title="目标序列", color="firebrick", overlaying="y", side="right"),
                        legend=dict(orientation="h",yanchor="bottom",y=1.02,xanchor="right",x=1),
                        height=500, width=900,
                        hovermode='x unified')
        fig.show()

    return composed_factor,time_weights, ind_minmax




def process_and_merge_factors(ind_clean, coal_index_EURUSD_m, col_name='EURUSD', max_corr_lead=15, corr_fil_1=0.2, 
                              tnp_fil_1=0.2, min_cyc=5, min_phase=2, f=30, max_lag_accept_range=1):
    """
    处理所有因子列，进行EMD分析和拐点匹配，并返回处理后的因子

    :param ind_clean: 包含因子的 DataFrame，每一列为一个因子
    :param coal_index_EURUSD_m: 煤炭指数数据
    :param col_name: 合并时煤炭指数的列名，默认为 'EURUSD'
    :param max_corr_lead: 因子最大可能领先期数
    :param corr_fil_1: 皮尔森相关系数筛选阈值
    :param tnp_fil_1: 拐点匹配度筛选阈值
    :param min_cyc: 最小周期长度
    :param min_phase: 最小相位长度
    :param f: 数据的频率，假设为每月一次
    :param max_lag_accept_range: 最大可接受的滞后期数
    :return: 处理后的因子（字典形式），包含每个因子的合并结果
    """
    factor = pd.DataFrame()
    processed_factors = {}  # 用字典存储处理后的因子结果

    # 遍历每一列因子（指标）及其序号
    for i, col in enumerate(ind_clean.columns):
        # 获取该列第一个非空值的位置（开始时间点）
        first_notnull_index = ind_clean[col].first_valid_index()

        # 从第一个有效值开始截断该列（避免前面是 NaN）
        truncated_ind = ind_clean[col][first_notnull_index:]

        # 截取对应长度的煤炭指数（从尾部截取同样长度）
        matching_coal = coal_index_EURUSD_m[-len(truncated_ind):]

        # 横向拼接成一个 DataFrame：第一列是当前指标，第二列是煤炭指数
        col_df = pd.concat([truncated_ind, matching_coal], axis=1)
        col_df.columns = [f'{col}', col_name]  # 使用传入的 col_name 作为第二列的名称

        # 插值处理：如果当前因子有缺失值，则进行线性插值（双向填充）
        if col_df.iloc[:, 0].isnull().sum() > 0:
            print(f"  [{i}] {col} 缺失值数量：{col_df.iloc[:, 0].isnull().sum()} → 执行线性插值")
            col_df.iloc[:, 0] = col_df.iloc[:, 0].interpolate(method='linear', limit_direction='both')

        # 将合并结果存入字典中
        processed_factors[f'ind_{i}_origin'] = col_df

        # 将每个因子的第一列（指标）拼接到 factor 中
        factor = pd.concat([factor, col_df.iloc[:, 0]], axis=1)
        factor.index = pd.to_datetime(factor.index)

    return processed_factors, factor





def process_factors_with_rolling_average(ind_clean, coal_index_EURUSD_m, factor, window=12):
    """
    处理所有因子列，检查列名是否符合“... : ... : ... : 累计值”格式，
    对符合条件的因子应用滚动平均，并更新因子数据。

    :param ind_clean: 包含因子的 DataFrame，每一列为一个因子
    :param coal_index_EURUSD_m: 煤炭指数数据
    :param factor: 用于存储因子数据的 DataFrame
    :param window: 滚动窗口大小，默认为12
    :return: 处理后的因子字典，更新后的 factor DataFrame
    """
    processed_index = []  # 存储已处理的因子索引
    processed_factors = {}  # 存储处理后的因子

    for i in range(ind_clean.shape[1]):
        df = ind_clean.iloc[:, i]  # 获取每个因子 DataFrame
        df_ = df.copy()

        col_name = df_.name  # 原始列名

        # 判断列名是否符合 '... : ... : ... : 累计值' 格式
        if re.match(r'.*?:.*?:.*?:.*累计值.*', col_name):
            # 计算滚动平均
            df_ = df_.rolling(window=window).mean()
            df_ = df_.dropna()

            # 构造新列名：原始列名 + '_MA'
            new_col_name = f"{col_name}_MA"

            # 存储处理后的 DataFrame
            processed_factors[f'ind_{i}_MA'] = df_

            # 更新 factor 第 i 列的数据
            if i < factor.shape[1]:
                col_i_name = factor.columns[i]
                factor[col_i_name] = np.nan
                factor.loc[df_.index, col_i_name] = df_
                factor.columns.values[i] = new_col_name

                processed_index.append(i)


    return processed_factors, factor

def process_factor_for_matching(factor, coal_index_EURUSD_m, factor_column_name, max_corr_lead=15, corr_fil_1=0.2, 
                                tnp_fil_1=0.2, min_cyc=5, min_phase=2, f=30, max_lag_accept_range=1):
    """
    对因子列进行EMD分析、拐点匹配和时间序列比较，并返回筛选结果

    :param factor: 包含多个因子的 DataFrame
    :param coal_index_EURUSD_m: 煤炭指数数据
    :param factor_column_name: 当前因子列的名称
    :param max_corr_lead: 因子最大可能领先期数
    :param corr_fil_1: 皮尔森相关系数筛选阈值
    :param tnp_fil_1: 拐点匹配度筛选阈值
    :param min_cyc: 最小周期长度
    :param min_phase: 最小相位长度
    :param f: 数据的频率，假设为每月一次
    :param max_lag_accept_range: 最大可接受的滞后期数
    :return: 筛选结果
    """
    # 处理当前因子
    m = factor[factor_column_name].dropna().index[0]
    n = factor[factor_column_name].dropna().index[-1]
    matched_ = coal_index_EURUSD_m[m:n]

    res, x_cycle, y_cycle = indicator_filteration_EMD(
        factor[factor_column_name].dropna().to_frame(),
        matched_,  # 用与因子对应的煤炭指数
        max_corr_lead=max_corr_lead,
        corr_fil_1=corr_fil_1,
        tnp_fil_1=tnp_fil_1,
        min_cyc=min_cyc,
        min_phase=min_phase,
        f=f,
        max_lag_accept_range=max_lag_accept_range
    )

    if res is not None and not res.empty:
        s2 = x_cycle
        s2.name = f'{res.index[0]}'

        # y (目标序列)
        s1 = y_cycle
        s1.name = '欧元美元_EMD'

        # 设置周期和相位长度
        c = min_cyc
        p = min_phase

        # 识别时间序列拐点
        d_x = Detect_Tp_of_Time_Series(s2, minimal_cycle_length=c, minimal_phase_length=p, log_file=None)
        d_y = Detect_Tp_of_Time_Series(s1, minimal_cycle_length=c, minimal_phase_length=p, log_file=None)

        # 匹配拐点
        match_results, details = Match_Tp_of_Two_Series(
            series1=s1, 
            series2=s2, 
            indicator1=d_y, 
            indicator2=d_x,
            freq_scaler=30,  # 频率（月频=30，周频=7） 
            minimal_cycle_length1=c, 
            minimal_cycle_length2=c,
            minimal_phase_length1=p, 
            minimal_phase_length2=p,
            log_file=None, 
            look_back_cache=res['最大向前匹配期数'].values,  # 最大匹配长度
            lookforward_cache=1,
            return_details=True
        )

        mp = details.get('匹配时点')

        # 对比两个时间序列
        Compare_Two_Series(s1, s2, d_y, d_x, save_plots=False, show_plots=True, matched_periods=mp)

        return match_results, details

    return None, None

# MA均线方法
  
def MA_process(series, N=12, showplots=False):
    """
    参数:
      series: Series
          输入的时间序列数据，要求数据为数值型，且索引为日期类型。
      N: int, 默认12
          移动平均窗口期数。
      showplots: bool, 默认False
          是否显示原始数据，比率的交互图表。
    
    返回:
      ratio_series: pandas Series
          原始数据除以对应的N日移动平均值，其名称格式为 {series.name}/MA{N}。
    """
    # 计算移动平均
    ma_series = series.rolling(window=N, min_periods=1).mean()
    # 计算比率
    ratio_series = series / ma_series
    # 重命名比率Series
    ratio_series.name = f'{series.name}'
    
    if showplots:
        fig_dual = go.Figure()

        # 添加原始数据轨迹（左侧 y 轴）
        fig_dual.add_trace(go.Scatter(
            x=series.index, 
            y=series, 
            mode='lines', 
            name='原始数据',
            hovertemplate='<b>%{x}</b><br>原始数据: %{y:.2f}<extra></extra>'
        ))
        
        # 添加比率数据轨迹（右侧 y 轴）
        fig_dual.add_trace(go.Scatter(
            x=ratio_series.index, 
            y=ratio_series, 
            mode='lines', 
            name=ratio_series.name,
            yaxis='y2',
            hovertemplate='<b>%{x}</b><br>比率: %{y:.2f}<extra></extra>'
        ))
        
        # 更新布局：配置双轴
        fig_dual.update_layout(
            title=f'{series.name} 原始数据与 {N} 期移动平均比率',
            xaxis=dict(title='日期'),
            yaxis=dict(title='原始数据'),
            yaxis2=dict(
                title='比率',
                overlaying='y',  # 共享 x 轴
                side='right'
            ),
            hovermode="x unified"
        )
        fig_dual.show()
    
    return ratio_series


def plot_with_tp(data, tp):
    
    fig = go.Figure()

    # 画主曲线
    fig.add_trace(go.Scatter(
        x=data.index,
        y=data.values,
        mode='lines',
        name=f"{data.name if data.name is not None else '数据'}",
        line=dict(color='royalblue', width=2)
    ))

    # 画峰值（上三角）
    peaks = tp[tp == 1]
    fig.add_trace(go.Scatter(
        x=peaks.index,
        y=data.loc[peaks.index],
        mode='markers',
        name='Peak',
        marker=dict(
            symbol='triangle-up',
            size=12,
            color='red'
        )
    ))

    # 画谷值（下三角）
    troughs = tp[tp == -1]
    fig.add_trace(go.Scatter(
        x=troughs.index,
        y=data.loc[troughs.index],
        mode='markers',
        name='Trough',
        marker=dict(
            symbol='triangle-down',
            size=12,
            color='green'
        )
    ))

    # 设置布局
    fig.update_layout(
        title=f"{data.name if data.name is not None else '数据'} 峰谷",
        xaxis_title='Date',
        yaxis_title='Value',
        template="plotly_white",
        width=1000,
        height=500,
        hovermode="x unified",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        )
    )

    fig.show()

# tp1 = Detect_Tp_of_Time_Series(london_gold_emd, minimal_cycle_length=5, minimal_phase_length=2)
# plot_with_tp(london_gold_emd, tp1)