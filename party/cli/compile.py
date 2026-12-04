#
# Copyright 2022 Benjamin Kiessling
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express
# or implied. See the License for the specific language governing
# permissions and limitations under the License.
"""
party.cli.compile
~~~~~~~~~~~~~~~~~

Command line driver for dataset compilation. Models are trained with
``ketos train --arch party|fete``.
"""
import click
import logging

from .util import _validate_manifests

logging.captureWarnings(True)
logger = logging.getLogger('party')


@click.command('compile')
@click.pass_context
@click.option('-o', '--output', type=click.Path(), default='dataset.arrow', help='Output dataset file')
@click.option('-F', '--files', default=None, multiple=True,
              callback=_validate_manifests, type=click.File(mode='r', lazy=True),
              help='File(s) with additional paths to training data.')
@click.option('-u', '--normalization', type=click.Choice(['NFD', 'NFKD', 'NFC', 'NFKC']),
              help='Ground truth normalization')
@click.option('-n', '--normalize-whitespace/--no-normalize-whitespace',
              help='Normalizes unicode whitespace')
@click.option('--max-side', type=click.IntRange(min=32), default=None,
              help='Downscale pages whose longer side exceeds this number of pixels (aspect ratio kept).')
@click.option('--allow-textless/--no-allow-textless', default=False,
              help='Include lines without text in the dataset')
@click.argument('ground_truth', nargs=-1, type=click.Path(exists=True, dir_okay=False))
def compile(ctx, **params):
    """
    Precompiles a binary dataset from a collection of XML files.
    """
    params = ctx.params.copy()
    params.update(ctx.meta)

    files = params.pop('files', [])
    ground_truth = list(params.pop('ground_truth', []))

    from .util import message

    if files:
        ground_truth.extend(files)

    if not ground_truth:
        raise click.UsageError('No training data was provided to the compile command. Use the `ground_truth` argument.')

    from party import dataset
    from rich.progress import Progress, TimeElapsedColumn, MofNCompleteColumn

    with Progress(*Progress.get_default_columns(),
                  TimeElapsedColumn(),
                  MofNCompleteColumn()) as progress:
        extract_task = progress.add_task('Compiling dataset', total=0, start=False, visible=True if not ctx.meta['verbose'] else False)

        def _update_bar(advance, total):
            if not progress.tasks[0].started:
                progress.start_task(extract_task)
            progress.update(extract_task, total=total, advance=advance)

        lang_counts, skipped = dataset.compile(ground_truth,
                                               params['output'],
                                               normalization=params['normalization'],
                                               normalize_whitespace=params['normalize_whitespace'],
                                               max_side=params['max_side'],
                                               allow_textless=params['allow_textless'],
                                               num_workers=max(1, params['num_workers'] or 1),
                                               callback=_update_bar)

    message(f'Output file written to {params["output"]}')
    message(f'Skipped {skipped["pages"]} unreadable pages and {skipped["lines"]} lines outside the page, '
            'with degenerate geometry, or overlong.')
    if lang_counts:
        message('Language statistics:')
        for lang, count in sorted(lang_counts.items(), key=lambda x: -x[1]):
            message(f'  {lang}: {count}')
