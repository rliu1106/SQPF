# -*- coding: utf-8 -*-
try:
    from termcolor import colored
except ImportError:
    def colored(text, *args, **kwargs):
        return text

class Logger:
    @staticmethod
    def info(msg):
        print(colored(msg, 'green', attrs=['bold']))

    @staticmethod
    def epoch_start(epoch):
        print(colored(f'Current Epoch {epoch}', 'red', 'on_yellow'))

    @staticmethod
    def epoch_end(epoch, total_loss, task_loss):
        print(colored(f'Epoch {epoch} | Total Loss: {total_loss:.4f} | Task Loss: {task_loss:.4f}', 'red', 'on_white'))

    @staticmethod
    def metric(phase, metric_name, score):
        color = 'on_yellow' if phase == 'test' else 'on_white'
        print(colored(f'{phase} Phase: Average {metric_name}: {score:.4f}', 'blue', color))

    @staticmethod
    def early_stop(epochs):
        print(colored(f'Early Stopping: No improvement for {epochs} epochs', 'red', 'on_white'))

    @staticmethod
    def best_result(val_score, test_score):
        print(colored(f'Best valid perf: {val_score:.4f}, Test perf accordingly: {test_score:.4f}', 'magenta',
                      attrs=['bold']))
