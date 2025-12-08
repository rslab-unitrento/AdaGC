#!/usr/bin/env python3
"""
Script for tuning the metaparameters with ray tune

@authors: Liu, Chenying; Perantoni, Gianmarco
"""
import os
import sys
import typing

# Gianmarco NOTE: This shouldn't be necessary if the repo is pip installed with
# `pip install -e .` from the repo root folder.

# appending self-defined package path
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(os.path.join(parent_dir, "src"))
import logging

from ray import train, tune

import lightning_training
import scripting


def train_func(config: dict[str, typing.Any], **kwargs):
    """Wrapper function to work with Ray tuning. Ray provide the config dict of
    metaparameters selected for the current trial, so this is used to inject them in the
    overall set of parameters that is kwargs. Here, some additional logic to handle tuple
    parameters and the trial name is used.

    Parameters
    ----------
    config : dict[str, typing.Any]
        Combination of metaparameters selected for this trial as a dictionary
    kwargs : dict[str, typing.Any]
        All other fixed arguments/parameters to be passed through to the training routine
    """
    trial_name = f"b{kwargs['batch_size']}"
    for k, v in config.items():  # the searched hyperparameters
        trial_name += f"_{k}{v}"
    kwargs.update(trial_name=trial_name, **config)

    match kwargs.get("loss_type", "AN"):
        case "GR":
            gr_beta = [
                kwargs.pop("w_0"),
                kwargs.pop("b_0"),
                kwargs.pop("w_max"),
                kwargs.pop("b_max"),
            ]
            kwargs.update(gr_beta=gr_beta)
            gr_alpha = [
                kwargs.pop("mu_0"),
                kwargs.pop("sigma_0"),
                kwargs.pop("mu_max"),
                kwargs.pop("sigma_max"),
            ]
            kwargs.update(gr_alpha=gr_alpha)
            gr_q = [kwargs.pop("q2"), kwargs.pop("q3")]
            kwargs.update(gr_q=gr_q)
    match kwargs.get("method", "none"):
        case "LAC":
            lac_thresholds = [
                kwargs.pop("lac_threshold1"),
                kwargs.pop("lac_threshold2"),
            ]
            kwargs.update(lac_thresholds=lac_thresholds)
    lightning_training.train_multilabel_model(**kwargs)


def meta_parameters_tuning(
    metaparameters: dict[str, list],
    ray_resume: bool = False,
    metric_columns: list[str] = ["Sval_gt_mAP", "Sval_ns_mAP"],
    resources: dict[str, int | float] = dict(cpu=16, gpu=0.5),
    target_metric: str = "Sval_ns_mAP",
    mode: typing.Literal["max", "min"] = "max",
    **kwargs,  # All the usual parameter for training a model
) -> None:
    """Metaparameters tuning main function. This sets Ray up for tuning with the standard
    Pytorch Lightning training routine.

    Parameters
    ----------
    metaparameters : dict[str, list]
        Dict mapping a metaparameter to the corresponding list of possible values
    ray_resume : bool, optional
        Whether this should resume a crashed ray tuning job, by default False
    metric_columns : list[str], optional
        List of metrics to show in the printed table during metaparameters tuning, by
        default ["Sval_gt_mAP", "Sal_ns_mAP"]
        (NOTE: This is also settable in the yaml config file)
    resources : dict[str, int  |  float], optional
        The resources to allocate for each trial, by default dict(cpu=16, gpu=0.5)
        (NOTE: This is also settable in the yaml config file)
    target_metric : str, optional
        The metric to optimize, must be one of the metrics in the metric_columns argument,
        by default "Sval_gt_mAP"
        (NOTE: This is also settable in the yaml config file)
    mode : typing.Literal['max', 'min'], optional
        Whether the target metric is meant to be maximized or minimized, by default "max"
        (NOTE: This is also settable in the yaml config file)
    kwargs : dict[str, typing.Any]
        All other fixed arguments/parameters to be passed through to the training routine,
        these are the arguments passed though the yaml config file

    Raises
    ------
    ValueError
        The Ray tune result is None, something went wrong!
    """
    logger = logging.getLogger(f"meta_parameters_tuning")
    search_space = {k: tune.grid_search(v) for k, v in metaparameters.items()}

    reporter = tune.CLIReporter(
        metric_columns=metric_columns,
        parameter_columns=list(metaparameters.keys()),
        sort_by_metric=True,
        max_report_frequency=120,
    )

    ray_trainer = tune.with_parameters(train_func, metric_columns=metric_columns, **kwargs)
    ray_trainer = tune.with_resources(ray_trainer, resources=resources)

    exp_name = (
        f"{kwargs['model_name']}_{kwargs['loss_type']}{'_'+kwargs['method'] if kwargs['method'] != 'none' else ''}"
    )

    if os.path.exists(os.path.expanduser(f"~/ray_results/{exp_name}")) and ray_resume:
        tuner = tune.Tuner.restore(
            os.path.expanduser(f"~/ray_results/{exp_name}"),
            trainable=ray_trainer,
            restart_errored=True,
            resume_unfinished=False,
            resume_errored=False,
        )
    else:
        tuner = tune.Tuner(
            ray_trainer,
            param_space=search_space,
            tune_config=tune.TuneConfig(
                metric=target_metric,
                mode=mode,
                num_samples=1,  # with tune.grid_search in the search space, each parameter combination in the grid will be sampled num_samples=1 times
            ),
            run_config=train.RunConfig(
                name=exp_name,
                progress_reporter=reporter,
                verbose=1,
            ),
        )

    results = tuner.fit()
    if results.num_errors > 0:
        raise RuntimeError(f"Ray tune failed {results.num_errors} trials!")
    best_result = results.get_best_result().config
    if best_result is None:
        logger.error("The Ray tune result is None, something went wrong!")
        raise ValueError("The Ray tune result is None, something went wrong!")
    logger.info(f"Best config is: {best_result}")


if __name__ == "__main__":
    scripting.logged_main(
        "Meta-parameters tuning",
        meta_parameters_tuning,
    )
