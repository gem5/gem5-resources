/*
 * Copyright (c) 2026 Akanksha Chaudhari, Matt Sinclair
 * (University of Wisconsin-Madison)
 * All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are
 * met: redistributions of source code must retain the above copyright
 * notice, this list of conditions and the following disclaimer;
 * redistributions in binary form must reproduce the above copyright
 * notice, this list of conditions and the following disclaimer in the
 * documentation and/or other materials provided with the distribution;
 * neither the name of the copyright holders nor the names of its
 * contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
 * "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
 * LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
 * A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
 * OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
 * SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
 * LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
 * DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
 * THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
 * (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */

#include "../defines.h"

int reference_bfs(const node_index_t *nodes, const edge_index_t *edges,
                  node_index_t start_node, level_t *levels,
                  edge_index_t *counts)
{
    node_index_t queue[N_NODES];
    unsigned head = 0;
    unsigned tail = 0;
    for (unsigned i = 0; i < N_NODES; ++i)
        levels[i] = MAX_LEVEL;
    for (unsigned i = 0; i < N_LEVELS; ++i)
        counts[i] = 0;
    if (start_node >= N_NODES)
        return 0;
    levels[start_node] = 0;
    counts[0] = 1;
    queue[tail++] = start_node;
    while (head < tail) {
        node_index_t node = queue[head++];
        edge_index_t begin = nodes[2 * node];
        edge_index_t end = nodes[2 * node + 1];
        if (begin > end || end > N_EDGES)
            return 0;
        for (edge_index_t edge = begin; edge < end; ++edge) {
            node_index_t next = edges[edge];
            if (next >= N_NODES)
                return 0;
            if (levels[next] == MAX_LEVEL) {
                int next_level = levels[node] + 1;
                if (next_level >= N_LEVELS)
                    return 0;
                levels[next] = next_level;
                ++counts[next_level];
                queue[tail++] = next;
            }
        }
    }
    return 1;
}
