"""Helper functions for the Tsetlin Machine analysis (preprocessing, metrics, clause analysis, plots)."""

from itertools import combinations_with_replacement

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

CLASS_NAMES = ['C1', 'C2', 'C3', 'C4']
POLARITY_NAMES = ['Positive', 'Negative']
# Labels of the clause blocks, in the order tmu stores them:
# for each class, positive-polarity clauses (+) first, then negative-polarity clauses (-).
BLOCK_LABELS = [f'{c}{p}' for c in CLASS_NAMES for p in ['+', '-']]


# ----------------------------------------------------------------------------- Data

def feature_discrimination(data, dtypes):
    """Split the columns of `data` into numerical, categorical, boolean and ordinal features
    following the variable types in `dtypes` (settings/dtypes.yml)."""
    groups = {g: data[dtypes.get(g) or []].columns for g in ['Numerical', 'Categorical', 'Boolean', 'Ordinal']}
    data_ = data.loc[:, groups['Numerical'].to_list() + groups['Categorical'].to_list()
                     + groups['Ordinal'].to_list() + groups['Boolean'].to_list()]
    return data_, groups['Numerical'], groups['Categorical'], groups['Boolean'], groups['Ordinal']


def make_quartile_bins(data, n_bins=4):
    """Bin each numerical column into quantile intervals (quartiles by default)."""
    for var in data.columns:
        data[var] = pd.qcut(data[var], q=np.linspace(0, 1, n_bins + 1), duplicates='drop')
    return data


# ----------------------------------------------------------------------------- Metrics

def predict_proba(model, X):
    """Class probabilities for a tmu TMClassifier: softmax over the (scaled) class sums."""
    if not np.array_equal(model.X_test, X):
        model.encoded_X_test = model.clause_banks[0].prepare_X(X)
        model.X_test = X.copy()

    Y = np.zeros((X.shape[0], model.number_of_classes))
    for e in range(X.shape[0]):
        class_sums = np.zeros(model.number_of_classes)
        for i in range(model.number_of_classes):
            clause_outputs = model.clause_banks[i].calculate_clause_outputs_predict(model.encoded_X_test, e)
            class_sums[i] = np.dot(model.weight_banks[i].get_weights(), clause_outputs).astype(np.int32)
        class_sums = class_sums * 4 / model.number_of_clauses
        Y[e, :] = np.exp(class_sums) / np.sum(np.exp(class_sums))
    return Y


def get_CI(score, n):
    """Half-width of the normal-approximation 95% confidence interval of a proportion-type score."""
    return 1.96 * np.sqrt(score * (1 - score) / n)


def get_confusion_df(y_train, y_pred_train, y_test, y_pred_test):
    """Confusion matrices (counts and row-normalised) for the training and test sets."""
    index = pd.MultiIndex.from_product([['Actual Value'], CLASS_NAMES])
    columns = pd.MultiIndex.from_product([['Predicted Value'], CLASS_NAMES])
    frames = {
        'Train Val': confusion_matrix(y_train, y_pred_train),
        'Test Val': confusion_matrix(y_test, y_pred_test),
        'Train': np.round(confusion_matrix(y_train, y_pred_train, normalize='true'), 3),
        'Test': np.round(confusion_matrix(y_test, y_pred_test, normalize='true'), 3),
    }
    return pd.concat({k: pd.DataFrame(v, index=index, columns=columns) for k, v in frames.items()}, axis=0)


# ----------------------------------------------------------------------------- Clauses

def _clause_literals(tm, clause, the_class, polarity, feat_names):
    """List of literals included in one clause (negated literals are prefixed with ¬)."""
    n_feats = len(feat_names)
    literals = []
    for k in range(n_feats * 2):
        if tm.get_ta_action(clause, k, the_class, polarity) == 1:
            literals.append(feat_names[k] if k < n_feats else f'¬{feat_names[k - n_feats]}')
    return literals


def get_clause_matrix(tm, X, Y):
    """One row per clause: class, polarity, precision, recall, the clause as text, and one column
    per binary feature (1 = literal included, 0 = negated literal included, empty = not used)."""
    feat_names = X.columns
    rows = []
    for c in range(tm.number_of_classes):
        for p in range(2):
            precision = tm.clause_precision(c, p, X.values, Y.values)
            recall = tm.clause_recall(c, p, X.values, Y.values)
            for j in range(int(tm.number_of_clauses / 2)):
                literals = _clause_literals(tm, j, c, p, feat_names)
                row = {'Class': CLASS_NAMES[c], 'Polarity': POLARITY_NAMES[p],
                       'Precision': precision[j], 'Recall': recall[j], 'Literals': ' ∧ '.join(literals)}
                for lit in literals:
                    row[lit.lstrip('¬')] = 0 if lit.startswith('¬') else 1
                rows.append(row)
    return pd.DataFrame(rows, columns=['Class', 'Polarity', 'Precision', 'Recall', 'Literals'] + list(feat_names))


def get_clauses(tm, x, y):
    """Dictionary {(class, polarity): {clause: {'Literals', 'Precision', 'N Activations'}}}."""
    clause_dict = {}
    class_size = int(tm.number_of_clauses / 2)
    activations = tm.transform(x.values).sum(axis=0)
    for c in range(tm.number_of_classes):
        for p in range(2):
            clause_dict[(c, p)] = {}
            precision = tm.clause_precision(c, p, x.to_numpy(copy=True), y.to_numpy(copy=True))
            for i in range(class_size):
                clause_idx = (2 * c) * class_size + p * class_size + i
                clause_dict[(c, p)][i] = {
                    'Literals': set(_clause_literals(tm, i, c, p, x.columns)),
                    'Precision': precision[i],
                    'N Activations': activations[clause_idx],
                }
    return clause_dict


def source_variable(feature, variables):
    """Original variable of a binary feature: 'OrdVar_1_2.0' -> 'OrdVar_1' (not 'OrdVar_10')."""
    feature = feature.lstrip('¬')
    for var in variables:
        if feature == var or feature.startswith(f'{var}_'):
            return var
    return None


def get_variable_importance(clause_matrix, variables):
    """Number of clauses of each class that contain at least one literal of each variable.
    A variable is counted once per clause, whatever the number of its literals in that clause."""
    importance = pd.DataFrame(0, index=variables, columns=CLASS_NAMES)
    for _, row in clause_matrix.iterrows():
        literals = row['Literals'].split(' ∧ ') if row['Literals'] else []
        for var in {source_variable(lit, variables) for lit in literals} - {None}:
            importance.loc[var, row['Class']] += 1
    importance['Total'] = importance.sum(axis=1)
    return importance.sort_values(by='Total', ascending=False)


def get_literal_frequency(tm, names):
    """Number of clauses that include each literal, per class and polarity, plus the total."""
    columns = [f'{c} {p}' for c in CLASS_NAMES for p in POLARITY_NAMES]
    frame = pd.DataFrame(columns=columns + ['Total'], index=names)
    for i in range(tm.number_of_classes):
        for p, negative in enumerate([False, True]):
            frame.iloc[:, 2 * i + p] = (tm.literal_importance(i, negated_features=False, negative_polarity=negative)
                                        + tm.literal_importance(i, negated_features=True, negative_polarity=negative))
    frame.iloc[:, -1] = tm.literal_clause_frequency()
    return frame


# ----------------------------------------------------------------------------- Similarity / co-occurrence

def jaccard_similarity(set1, set2):
    union = len(set1 | set2)
    return len(set1 & set2) / union if union else 0


def get_similarity_matrix(tm, clauses_dict):
    """Jaccard similarity between the literal sets of every pair of clauses (4n x 4n)."""
    all_sets = [item['Literals'] for key in clauses_dict for item in clauses_dict[key].values()]
    size = tm.number_of_clauses * tm.number_of_classes
    sim = np.zeros([size, size])
    for i, s1 in enumerate(all_sets):
        for j, s2 in enumerate(all_sets):
            sim[i, j] = jaccard_similarity(s1, s2)
    return sim


def mean_coactivation(cco, block_a, block_b, n_clauses):
    """Mean co-activation between two clause blocks, e.g. mean_coactivation(cco, 'C1+', 'C3-', 150)."""
    size = int(n_clauses / 2)
    a, b = BLOCK_LABELS.index(block_a), BLOCK_LABELS.index(block_b)
    return np.mean(cco[a * size:(a + 1) * size, b * size:(b + 1) * size])


# ----------------------------------------------------------------------------- Plots

def _format_block_axes(ax, n_clauses, label_kwargs=None):
    """Grid lines between the clause blocks and block labels in the middle of each block."""
    half = int(n_clauses / 2)
    ax.set_xticks(np.arange(0, 4 * n_clauses, half))
    ax.set_yticks(np.arange(0, 4 * n_clauses, half))
    ax.grid()
    ax.tick_params(labelbottom=False, labeltop=False, labelleft=False, labelright=False,
                   bottom=False, top=False, left=False, right=False)

    minor = np.arange(int(n_clauses / 4), 4 * n_clauses, half)
    ax.minorticks_on()
    ax.set_xticks(minor, minor=True)
    ax.set_yticks(minor, minor=True)
    ax.set_xticklabels(BLOCK_LABELS, minor=True)
    ax.set_yticklabels(BLOCK_LABELS, minor=True)
    label_kwargs = label_kwargs or dict(labelbottom=True, labeltop=True, labelleft=True, labelright=True)
    ax.tick_params(which='minor', bottom=False, top=False, left=False, right=False, **label_kwargs)


def get_cco_plot(matrix, n_clauses, cmap='Blues', title='Clause Co-Occurrence Matrix'):
    """Plot a 4n x 4n clause matrix (co-occurrence or similarity) with the clause blocks marked."""
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.imshow(matrix, cmap=cmap)
    _format_block_axes(ax, n_clauses)
    ax.set_title(title)
    plt.show()
    return fig, ax


def get_filtered_cco_plots(x, y, tm, cmap='Blues'):
    """Clause co-occurrence matrices computed separately for the samples of each class (2 x 2 grid)."""
    fig, axs = plt.subplots(2, 2, figsize=(10, 10), sharex=True, sharey=True)
    tick_label = {0: dict(labelbottom=False, labeltop=True, labelleft=True, labelright=False),
                  1: dict(labelbottom=False, labeltop=True, labelleft=False, labelright=True),
                  2: dict(labelbottom=True, labeltop=False, labelleft=True, labelright=False),
                  3: dict(labelbottom=True, labeltop=False, labelleft=False, labelright=True)}
    for i, ax in enumerate(axs.flatten()):
        x_class = x[y.reset_index(drop=True) == i]
        cco = tm.clause_co_occurrence(x_class.values, percentage=True).toarray()
        ax.imshow(cco, cmap=cmap)
        _format_block_axes(ax, tm.number_of_clauses, label_kwargs=tick_label[i])
        ax.set_title(f'{CLASS_NAMES[i]} CCO Matrix')
    plt.tight_layout()
    plt.show()
    return fig, axs


def save_figure(fig, path, dpi=300):
    """Save a figure as PNG and SVG."""
    fig.savefig(f'{path}.png', format='png', dpi=dpi, bbox_inches='tight')
    fig.savefig(f'{path}.svg', format='svg', bbox_inches='tight')
