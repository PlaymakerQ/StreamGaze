"""
StreamGaze QA Task Filtering Package

This package contains filtering functions for various QA task types.
"""

import importlib


_FILTER_EXPORTS = {
    'filter_future_action': ('future_action', 'filter_future_action'),
    'filter_future_remind_hard': ('future_remind_hard', 'filter_future_remind_hard'),
    'filter_future_remind_easy': ('future_remind_easy', 'filter_future_remind_easy'),
    'filter_present_attr': ('present_attr', 'filter_present_attr'),
    'filter_present_ident': ('present_ident', 'filter_present_ident'),
    'filter_past_next_after_group': ('past_next_after_group', 'filter_past_next_after_group'),
    'filter_past_scene_reconstruction': (
        'past_scene_reconstruction',
        'filter_past_scene_reconstruction',
    ),
    'filter_past_transition_pattern': (
        'past_transition_pattern',
        'filter_past_transition_pattern',
    ),
}


def __getattr__(name):
    if name not in _FILTER_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    module_name, function_name = _FILTER_EXPORTS[name]
    module = importlib.import_module(f'.{module_name}', __name__)
    value = getattr(module, function_name)
    globals()[name] = value
    return value

__all__ = [
    'filter_future_action',
    'filter_future_remind_hard',
    'filter_future_remind_easy',
    'filter_present_attr',
    'filter_present_ident',
    'filter_past_next_after_group',
    'filter_past_scene_reconstruction',
    'filter_past_transition_pattern',
]
