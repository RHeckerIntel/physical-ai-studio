// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it, rs } from '@rstest/core';
import { screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { HttpResponse } from 'msw';

import { http } from '../../../api/utils';
import { server } from '../../../msw-node-setup';
import { render } from '../../../test-utils/render';
import { PartControlsProvider, usePartControls } from './part-controls';

const send = rs.fn(async () => ({
    type: 'ack',
    request_id: '1',
    ok: false,
    error: {
        message: 'This would unload dataset',
        error_code: 'incompatible_parts',
        parts: [{ part: 'dataset', name: 'Blocks', reasons: ["camera 'wrist': no such camera"] }],
    },
}));

let sessionState: { environment: { environment_id: string } } | null = null;

rs.mock('../runtime-session-provider', () => ({
    savedEnvironmentDraft: rs.fn(),
    useRuntimeSession: () => ({ state: sessionState, loading: null, send }),
}));
rs.mock('../../projects/use-project', () => ({
    useProjectId: () => ({ project_id: 'project-1' }),
    useProject: () => ({ datasets: [] }),
}));

const draft = { id: 'environment-2', name: 'Franka bench', robots: [], cameras: [] };

const SwapDatasetButton = () => {
    const { act } = usePartControls();
    return <button onClick={() => act('dataset', 'swap')}>Swap dataset</button>;
};

const LoadButton = () => {
    const { loadEnvironmentDraft } = usePartControls();
    return <button onClick={() => loadEnvironmentDraft(draft)}>Load it</button>;
};

describe('PartControlsProvider loading an environment draft', () => {
    it('asks before unloading parts the environment does not fit, as a swap does', async () => {
        server.use(
            http.get('/api/projects/{project_id}/environments', () => HttpResponse.json([])),
            http.get('/api/projects/{project_id}/models', () => HttpResponse.json([]))
        );
        render(
            <PartControlsProvider>
                <LoadButton />
            </PartControlsProvider>
        );

        await userEvent.setup().click(screen.getByRole('button', { name: 'Load it' }));

        expect(await screen.findByText('Unload parts that no longer fit?')).toBeInTheDocument();
        await waitFor(() =>
            expect(send).toHaveBeenCalledWith({
                command: 'load_environment',
                environment: draft,
                unload_incompatible: false,
            })
        );
    });
});

describe('PartControlsProvider swapping the dataset', () => {
    it('creates a new dataset for the loaded environment and loads it', async () => {
        sessionState = { environment: { environment_id: 'environment-2' } };
        send.mockResolvedValueOnce({ type: 'ack', request_id: '1', ok: true } as never);
        const created = rs.fn();
        server.use(
            http.get('/api/projects/{project_id}/environments', () =>
                HttpResponse.json([
                    { id: 'environment-1', name: 'SO-101 desk', robots: [], cameras: [] },
                    { id: 'environment-2', name: 'Franka bench', robots: [], cameras: [] },
                ] as never)
            ),
            http.get('/api/projects/{project_id}/models', () => HttpResponse.json([])),
            http.post('/api/dataset', async ({ request }) => {
                const body = (await request.json()) as Record<string, unknown>;
                created(body);
                return HttpResponse.json(body as never);
            })
        );
        render(
            <PartControlsProvider>
                <SwapDatasetButton />
            </PartControlsProvider>
        );
        const user = userEvent.setup();

        await user.click(screen.getByRole('button', { name: 'Swap dataset' }));
        await user.click(await screen.findByRole('button', { name: 'Create new dataset' }));

        expect(await screen.findByRole('heading', { name: 'Create new dataset' })).toBeInTheDocument();
        await user.type(screen.getByRole('textbox', { name: /Dataset name/ }), 'Corrections');
        await user.click(screen.getByRole('button', { name: 'Save' }));

        await waitFor(() =>
            expect(created).toHaveBeenCalledWith(
                expect.objectContaining({ name: 'Corrections', environment_id: 'environment-2' })
            )
        );
        const { id } = created.mock.calls[0][0] as { id: string };
        await waitFor(() => expect(send).toHaveBeenCalledWith({ command: 'load_dataset', dataset_id: id }));
    });
});
