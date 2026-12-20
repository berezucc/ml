import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def summarize_runs(repo, part, stage, table, threshold=None):
    rows = []
    for row in table.to_dict('records'):
        source_stage = row.get('stage', stage)
        history = pd.read_csv(repo / f'neural-optimization/results/{part}/{source_stage}' / row['run'] / 'history.csv')
        row['loss_gap'] = row['val_loss'] - row['train_loss']
        if threshold is not None:
            reached = history[history.val_loss <= threshold]
            row['threshold'] = threshold
            row['reached_threshold'] = not reached.empty
            row['updates_to_threshold'] = None if reached.empty else int(reached.iloc[0].gradient_evals)
            row['seconds_to_threshold'] = None if reached.empty else float(reached.iloc[0].elapsed_seconds)
        rows.append(row)
    result = pd.DataFrame(rows)
    root = repo / f'neural-optimization/results/{part}'
    result.to_csv(root / f'{stage}_metrics.csv', index=False)
    group = 'config_id' if part == 'regularization' else 'method'
    summary = result.groupby([group, 'fold']).agg(
        seeds=('seed', 'size'), val_loss=('val_loss', 'median'),
        val_loss_std=('val_loss', 'std'), val_macro_f1=('val_macro_f1', 'median'),
        val_balanced_accuracy=('val_balanced_accuracy', 'median'),
        loss_gap=('loss_gap', 'median'), updates=('gradient_evals', 'median'),
        seconds=('elapsed_seconds', 'median')).reset_index()
    summary.to_csv(root / f'{stage}_by_fold.csv', index=False)
    return result, summary


def plot_trajectories(repo, part, stage, table, axis='gradient_evals', labels=None, threshold=None):
    root = repo / f'neural-optimization/results/{part}/{stage}'
    output = repo / f'neural-optimization/figures/{part}'
    output.mkdir(parents=True, exist_ok=True)
    group = 'config_id' if part == 'regularization' else 'method'
    names = list(table[group].unique())
    colors = plt.get_cmap('tab10').colors
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for fold, ax in zip((1, 2, 3), axes):
        for index, name in enumerate(names):
            subset = table[(table.fold == fold) & (table[group] == name)]
            traces = [pd.read_csv(root.parent / getattr(row, 'stage', stage) / row.run / 'history.csv')
                      for row in subset.itertuples()]
            start = max(t[axis].iloc[0] for t in traces)
            end = min(t[axis].iloc[-1] for t in traces)
            grid = np.linspace(start, end, 250)
            values = [t.val_loss.to_numpy()[np.searchsorted(t[axis], grid, side='right') - 1] for t in traces]
            low, median, high = np.quantile(values, [0.25, 0.5, 0.75], axis=0)
            label = labels.get(name, name) if labels else name
            ax.step(grid, median, where='post', color=colors[index], label=label)
            ax.fill_between(grid, low, high, step='post', color=colors[index], alpha=0.12)
        if threshold is not None:
            ax.axhline(threshold, color='0.4', linestyle=':', linewidth=1)
        ax.set(title=f'Fold {fold}', xlabel='Minibatch updates' if axis == 'gradient_evals' else 'Elapsed seconds')
        ax.grid(alpha=0.2)
    axes[0].set_ylabel('Validation cross-entropy')
    handles, names = axes[-1].get_legend_handles_labels()
    fig.legend(handles, names, loc='lower center', ncol=min(len(names), 7), fontsize=8)
    fig.suptitle('Median and IQR across three seeds; curves end at common observed budget', fontsize=11)
    fig.tight_layout(rect=(0, 0.1, 1, 0.96))
    fig.savefig(output / f'{stage}_{axis}.png', dpi=300)
    return fig


def plot_endpoints(repo, part, table, labels=None, filename='main_endpoints.png'):
    group = 'config_id' if part == 'regularization' else 'method'
    names = list(table[group].unique())
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, metric, title in zip(axes, ('val_loss', 'loss_gap', 'elapsed_seconds'),
                                ('Validation cross-entropy', 'Validation minus train loss', 'Elapsed seconds')):
        for pos, name in enumerate(names):
            values = table[table[group] == name].sort_values(['fold', 'seed'])[metric]
            ax.scatter(pos + np.linspace(-0.15, 0.15, len(values)), values, s=22, alpha=0.7)
            ax.plot([pos - 0.2, pos + 0.2], [values.median()] * 2, color='black', linewidth=2)
        ax.set(xticks=range(len(names)), xticklabels=[labels.get(n, n) if labels else n for n in names], ylabel=title)
        ax.tick_params(axis='x', rotation=35)
        ax.grid(axis='y', alpha=0.2)
    fig.suptitle('Dots are fold/seed fits; bars mark medians', fontsize=11)
    fig.tight_layout()
    output = repo / f'neural-optimization/figures/{part}'
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / filename, dpi=300)
    return fig
