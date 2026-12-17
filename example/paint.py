import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# 读取数据
df = pd.read_csv('800_38_12h_30_3_return_ridge_fixed_0.0005_sim_rtz_money.csv')
# df1 = pd.read_csv('800_38_12h_30_3_return_dlinear_0.0005_sim_rtz_money.csv')
# df2 = pd.read_csv('800_38_12h_30_3_zscore_0.0005_sim_rtz_money.csv')


def plot_with_hover(data, title):
    fig, ax = plt.subplots(figsize=(10, 5))

    # 绘制折线图，x轴使用数字索引以便精确计算鼠标位置
    x_idx = np.arange(len(data))
    #ax.plot(x_idx, data['money'], label='money')
    ax.plot(x_idx, data['clear_money'], label='clear_money')
    ax.set_title(title)
    ax.legend()
    ax.grid(True, linestyle='--', alpha=0.5)

    # 动态更新 X 轴日期刻度（适配缩放后的可视范围）
    def update_xticks():
        xlim = ax.get_xlim()
        start = max(0, int(np.floor(xlim[0])))
        end = min(len(data) - 1, int(np.ceil(xlim[1])))
        if end > start:
            step = max(1, (end - start) // 8)
            xticks = np.arange(start, end + 1, step)
            ax.set_xticks(xticks)
            ax.set_xticklabels(data['date'].iloc[xticks], rotation=15)

    update_xticks()

    # 初始化垂直参考线
    vline = ax.axvline(x=0, color='gray', linestyle='--', linewidth=1, visible=False)

    # 初始化悬浮提示框
    annot = ax.annotate(
        "", xy=(0, 0), xytext=(15, 15), textcoords="offset points",
        bbox=dict(boxstyle="round,pad=0.5", fc="lightyellow", ec="gray", alpha=0.9),
        arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=0")
    )
    annot.set_visible(False)

    # 鼠标移动事件处理函数
    def on_move(event):
        if event.inaxes == ax and event.xdata is not None:
            idx = int(round(event.xdata))
            if 0 <= idx < len(data):
                row = data.iloc[idx]

                # 更新参考线位置
                vline.set_xdata([idx, idx])
                vline.set_visible(True)

                # 更新提示框位置和文本内容
                text = (
                    f"Date: {row['date']}\n"
                    f"Clear Money: {row['clear_money']:.2f}"
                )
                annot.set_text(text)

                # 根据当前可视范围动态判断提示框方向，防止缩放后超出右边界
                xlim = ax.get_xlim()
                if idx > xlim[0] + (xlim[1] - xlim[0]) * 0.75:
                    annot.set_position((-140, 15))
                else:
                    annot.set_position((15, 15))

                annot.set_visible(True)
                fig.canvas.draw_idle()
        else:
            if annot.get_visible() or vline.get_visible():
                annot.set_visible(False)
                vline.set_visible(False)
                fig.canvas.draw_idle()

    # 鼠标滚轮缩放事件处理函数（支持 X 轴和 Y 轴同步缩放）
    def on_scroll(event):
        if event.inaxes != ax or event.xdata is None or event.ydata is None:
            return

        base_scale = 1.2
        if event.button == 'up':
            scale_factor = 1 / base_scale  # 向上滚动：放大
        elif event.button == 'down':
            scale_factor = base_scale      # 向下滚动：缩小
        else:
            return

        cur_xlim = ax.get_xlim()
        cur_ylim = ax.get_ylim()
        xdata, ydata = event.xdata, event.ydata

        # 以鼠标当前位置为中心计算新的 X 轴和 Y 轴范围
        new_width = (cur_xlim[1] - cur_xlim[0]) * scale_factor
        new_height = (cur_ylim[1] - cur_ylim[0]) * scale_factor

        relx = (cur_xlim[1] - xdata) / (cur_xlim[1] - cur_xlim[0])
        rely = (cur_ylim[1] - ydata) / (cur_ylim[1] - cur_ylim[0])

        ax.set_xlim([xdata - new_width * (1 - relx), xdata + new_width * relx])
        ax.set_ylim([ydata - new_height * (1 - rely), ydata + new_height * rely])

        update_xticks()
        fig.canvas.draw_idle()

    # 绑定悬停与滚轮缩放事件
    fig.canvas.mpl_connect("motion_notify_event", on_move)
    fig.canvas.mpl_connect("scroll_event", on_scroll)


# 生成图表
plot_with_hover(df, 'money')
# plot_with_hover(df1, 'money1')
# plot_with_hover(df2, 'money2')

plt.show()
