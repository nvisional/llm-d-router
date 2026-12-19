/*
Copyright 2026 The llm-d Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

package approximateprefix

import (
	"math/rand/v2"
	"slices"
	"strconv"
	"sync"
	"testing"

	"github.com/stretchr/testify/require"
)

func TestRecentWindowOwnsHashesAndSnapshots(t *testing.T) {
	w := newRecentWindow(4)
	hashes := []blockHash{1, 2}
	w.record("ep", hashes)
	hashes[0] = 99
	require.Equal(t, [][]blockHash{{1, 2}}, w.snapshot("ep"))

	snapshot := w.snapshot("ep")
	snapshot[0][0] = 88
	snapshot[0] = []blockHash{77}
	require.Equal(t, [][]blockHash{{1, 2}}, w.snapshot("ep"))

	snapshot = w.snapshot("ep")
	for i := range 20 {
		w.record("ep", []blockHash{blockHash(i + 3)})
	}
	w.removePrompt("ep", []blockHash{22})
	w.forget("ep")
	require.Equal(t, [][]blockHash{{1, 2}}, snapshot)
}

func TestRecentWindowRemoveDuplicatesAndContinue(t *testing.T) {
	w := newRecentWindow(6)
	w.record("ep", []blockHash{9, 9})
	w.record("ep", []blockHash{1, 2})
	w.record("ep", []blockHash{3})
	w.record("ep", []blockHash{1, 2})
	require.Equal(t, [][]blockHash{{1, 2}, {3}, {1, 2}}, w.snapshot("ep"))

	w.removePrompt("ep", []blockHash{1, 2})
	w.record("ep", []blockHash{4, 5, 6, 7, 8})
	require.Equal(t, [][]blockHash{{3}, {4, 5, 6, 7, 8}}, w.snapshot("ep"))
	w.record("ep", []blockHash{9})
	require.Equal(t, [][]blockHash{{4, 5, 6, 7, 8}, {9}}, w.snapshot("ep"))
	w.removePrompt("ep", []blockHash{4, 5, 6, 7, 8})
	w.removePrompt("ep", []blockHash{9})
	require.Nil(t, w.snapshot("ep"))
	w.record("ep", []blockHash{10, 11, 12, 13, 14, 15, 16})
	require.Equal(t, [][]blockHash{{10, 11, 12, 13, 14, 15}}, w.snapshot("ep"))
}

func TestRecentWindowMatchesReference(t *testing.T) {
	for _, budget := range []int{1, 2, 3, 7, 32} {
		t.Run(strconv.Itoa(budget), func(t *testing.T) {
			w := newRecentWindow(budget)
			want := make(map[string][][]blockHash)
			rng := rand.New(rand.NewPCG(1, uint64(budget)))
			endpoints := []string{"ep-a", "ep-b", "ep-c"}
			for step := range 4000 {
				id := endpoints[rng.IntN(len(endpoints))]
				hashes := make([]blockHash, rng.IntN(2*budget+1))
				for i := range hashes {
					hashes[i] = blockHash(rng.Uint64N(4))
				}
				switch rng.IntN(10) {
				case 0:
					w.forget(id)
					delete(want, id)
				case 1, 2, 3:
					// Also withdraw known records, including duplicate sequences.
					if len(want[id]) > 0 && rng.IntN(2) == 0 {
						hashes = slices.Clone(want[id][rng.IntN(len(want[id]))])
					}
					w.removePrompt(id, hashes)
					prompt := hashes[:min(len(hashes), budget)]
					want[id] = slices.DeleteFunc(want[id], func(p []blockHash) bool {
						return slices.Equal(p, prompt)
					})
				default:
					w.record(id, hashes)
					want[id] = referenceRecentRecord(want[id], hashes, budget)
				}
				for _, endpoint := range endpoints {
					got := w.snapshot(endpoint)
					if len(want[endpoint]) == 0 {
						require.Nil(t, got, "step %d endpoint %s", step, endpoint)
					} else {
						require.Equal(t, want[endpoint], got, "step %d endpoint %s", step, endpoint)
					}
				}
			}
		})
	}
}

// referenceRecentRecord recomputes the budget from all records on every append.
func referenceRecentRecord(prompts [][]blockHash, hashes []blockHash, budget int) [][]blockHash {
	if len(hashes) == 0 {
		return prompts
	}
	prompts = append(prompts, slices.Clone(hashes[:min(len(hashes), budget)]))
	total := 0
	for _, p := range prompts {
		total += len(p)
	}
	for total > budget {
		total -= len(prompts[0])
		prompts = prompts[1:]
	}
	return slices.Clone(prompts)
}

func TestRecentWindowConcurrentAccess(t *testing.T) {
	w := newRecentWindow(32)
	var wg sync.WaitGroup
	for worker := range 4 {
		wg.Go(func() {
			id := strconv.Itoa(worker)
			for i := range 200 {
				hashes := []blockHash{blockHash(i), blockHash(i + 1)}
				w.record(id, hashes)
				w.record("shared", hashes)
				w.snapshot("shared")
				w.removePrompt("shared", hashes)
				if i%7 == 0 {
					w.forget("shared")
				}
			}
		})
	}
	wg.Wait()
	for worker := range 4 {
		require.Equal(t, 16, len(w.snapshot(strconv.Itoa(worker))))
	}
	total := 0
	for _, p := range w.snapshot("shared") {
		total += len(p)
	}
	require.LessOrEqual(t, total, w.max)
}

func BenchmarkRecentWindowRecord(b *testing.B) {
	for _, promptHashes := range []int{1, 64} {
		for _, budget := range []int{256, 4096, defaultLRUCapacityPerServer} {
			b.Run("hashes="+strconv.Itoa(promptHashes)+"/budget="+strconv.Itoa(budget), func(b *testing.B) {
				w := newRecentWindow(budget)
				hashes := make([]blockHash, promptHashes)
				for i := range hashes {
					hashes[i] = blockHash(i)
				}
				for range budget / promptHashes {
					w.record("ep", hashes)
				}
				b.ReportAllocs()
				b.ResetTimer()
				for b.Loop() {
					w.record("ep", hashes)
				}
			})
		}
	}
}

func BenchmarkRecentWindowRecordAndSnapshot(b *testing.B) {
	for _, budget := range []int{256, 4096} {
		b.Run(strconv.Itoa(budget), func(b *testing.B) {
			w := newRecentWindow(budget)
			hashes := []blockHash{1}
			for range budget {
				w.record("ep", hashes)
			}
			b.ReportAllocs()
			b.ResetTimer()
			b.RunParallel(func(pb *testing.PB) {
				for pb.Next() {
					w.record("ep", hashes)
					w.snapshot("ep")
				}
			})
		})
	}
}

// keySetOf is keySet without a caller-supplied buffer.
func keySetOf(w *recentWindow, endpointID string) map[string]struct{} {
	keys, _ := w.keySet(endpointID, nil)
	return keys
}

// Guards the stored-prompt invariant documented on recentWindow.
func TestRecentWindowNeverModifiesStoredPrompts(t *testing.T) {
	w := newRecentWindow(12)
	entries := make([][]blockHash, 6)
	for i := range entries {
		entries[i] = w.record("ep", []blockHash{blockHash(10 * i), blockHash(10*i + 1)})
	}
	ep := w.load("ep")
	held := slices.Clone(ep.prompts[ep.start:])
	want := copyPromptHashes(held)

	w.replace("ep", entries[2], []blockHash{70, 71, 72})
	w.removePrompt("ep", []blockHash{30, 31})
	// Enough records to evict every held prompt and compact the outer slice.
	for i := range 40 {
		w.record("ep", []blockHash{blockHash(100 + i), blockHash(200 + i)})
	}
	w.record("ep", make([]blockHash, 50))
	w.forget("ep")

	require.Equal(t, want, held)
}

func TestRecentWindowKeySetConcurrentWithWrites(t *testing.T) {
	w := newRecentWindow(64)
	var wg sync.WaitGroup
	for worker := range 4 {
		wg.Go(func() {
			for i := range 300 {
				hashes := []blockHash{blockHash(i), blockHash(worker)}
				entry := w.record("ep", hashes)
				if i%5 == 0 {
					w.replace("ep", entry, []blockHash{blockHash(i), 1, 2})
				}
				if i%7 == 0 {
					w.removePrompt("ep", hashes)
				}
				if i%50 == 0 {
					w.forget("ep")
				}
			}
		})
	}
	wg.Go(func() {
		for range 600 {
			keySetOf(w, "ep")
		}
	})
	wg.Wait()

	want := map[string]struct{}{}
	for _, prompt := range w.snapshot("ep") {
		want[promptKey(prompt)] = struct{}{}
	}
	got := keySetOf(w, "ep")
	require.Len(t, got, len(want))
	for key := range want {
		require.Contains(t, got, key)
	}
}

// BenchmarkRecentWindowRecordDuringKeySet measures record on one endpoint while
// another goroutine keeps building the key set of a full default window on a
// different endpoint.
func BenchmarkRecentWindowRecordDuringKeySet(b *testing.B) {
	w := newRecentWindow(defaultLRUCapacityPerServer)
	const prompts = 4
	prompt := make([]blockHash, defaultLRUCapacityPerServer/prompts)
	for i := range prompt {
		prompt[i] = blockHash(i + 1)
	}
	for range prompts {
		w.record("full", prompt)
	}

	stop := make(chan struct{})
	var wg sync.WaitGroup
	wg.Go(func() {
		var scratch []byte
		for {
			select {
			case <-stop:
				return
			default:
				_, scratch = w.keySet("full", scratch)
			}
		}
	})

	hashes := []blockHash{1}
	for b.Loop() {
		w.record("other", hashes)
	}
	close(stop)
	wg.Wait()
}

func TestRecentWindowKeySetMatchesPromptKey(t *testing.T) {
	w := newRecentWindow(8)
	require.Nil(t, keySetOf(w, "missing"))

	w.record("ep", []blockHash{1, 2})
	w.record("ep", []blockHash{3})
	w.record("ep", []blockHash{1, 2})
	w.record("other", []blockHash{9})

	keysOf := func(id string) map[string]struct{} {
		want := map[string]struct{}{}
		for _, prompt := range w.snapshot(id) {
			want[promptKey(prompt)] = struct{}{}
		}
		return want
	}
	// Two copies of {1, 2} and one {3}: different lengths, and the duplicate
	// collapses to one key. The other endpoint stays out of this set.
	got, buf := w.keySet("ep", nil)
	require.Equal(t, keysOf("ep"), got)
	require.Len(t, got, 2)
	_, other := got[promptKey([]blockHash{9})]
	require.False(t, other)

	// A buffer reused for another endpoint must not change keys already stored.
	otherKeys, _ := w.keySet("other", buf)
	require.Equal(t, map[string]struct{}{promptKey([]blockHash{9}): {}}, otherKeys)
	require.Equal(t, keysOf("ep"), got)

	// Longer than the window, so the stored entry is head-capped and the
	// earlier prompts are evicted.
	w.record("ep", []blockHash{4, 5, 6, 7, 8, 9, 10, 11, 12, 13})
	require.Equal(t, keysOf("ep"), keySetOf(w, "ep"))
	require.Equal(t, [][]blockHash{{4, 5, 6, 7, 8, 9, 10, 11}}, w.snapshot("ep"))

	w.forget("ep")
	require.Nil(t, keySetOf(w, "ep"))
}

func TestRecentWindowMultiEndpointConcurrency(t *testing.T) {
	const (
		endpoints = 8
		iters     = 200
	)
	w := newRecentWindow(64)
	var wg sync.WaitGroup
	for epIdx := range endpoints {
		id := "ep-" + strconv.Itoa(epIdx)
		wg.Go(func() {
			var scratch []byte
			for i := range iters {
				h := []blockHash{blockHash(epIdx*1000 + i), blockHash(i)}
				entry := w.record(id, h)
				if i%4 == 0 {
					w.replace(id, entry, []blockHash{blockHash(epIdx*1000 + i), blockHash(i), 999})
				}
				if i%6 == 0 {
					_ = w.snapshot(id)
				}
				if i%8 == 0 {
					_, scratch = w.keySet(id, scratch)
				}
				if i%10 == 0 {
					w.removePrompt(id, h)
				}
				if i%50 == 0 {
					w.forget(id)
				}
			}
			// Final write after the last forget must be visible to snapshot and keySet.
			final := []blockHash{blockHash(epIdx*1000 + iters), 42}
			w.record(id, final)
		})
	}
	wg.Wait()

	for epIdx := range endpoints {
		id := "ep-" + strconv.Itoa(epIdx)
		final := []blockHash{blockHash(epIdx*1000 + iters), 42}
		snap := w.snapshot(id)
		require.NotEmpty(t, snap)
		require.Equal(t, final, snap[len(snap)-1])
		keys := keySetOf(w, id)
		require.Contains(t, keys, promptKey(final))
	}
}

func TestRecentWindowRecordConcurrentWithForget(t *testing.T) {
	w := newRecentWindow(32)
	const workers = 4
	const iters = 300
	var wg sync.WaitGroup
	for worker := range workers {
		wg.Go(func() {
			for i := range iters {
				w.record("ep", []blockHash{blockHash(worker*1000 + i)})
			}
		})
	}
	wg.Go(func() {
		for range iters {
			w.forget("ep")
		}
	})
	wg.Wait()

	// After all concurrent forgets finish, a subsequent record must land in a live window.
	sentinel := []blockHash{99999}
	w.record("ep", sentinel)
	snap := w.snapshot("ep")
	require.NotEmpty(t, snap)
	require.Equal(t, sentinel, snap[len(snap)-1])
}

// BenchmarkRecentWindowParallelEndpoints measures concurrent record throughput
// across distinct endpoints to expose cross-endpoint lock contention.
func BenchmarkRecentWindowParallelEndpoints(b *testing.B) {
	const numEndpoints = 16
	w := newRecentWindow(defaultLRUCapacityPerServer)
	ids := make([]string, numEndpoints)
	for i := range numEndpoints {
		ids[i] = "ep-" + strconv.Itoa(i)
		w.record(ids[i], []blockHash{blockHash(i + 1)})
	}
	hashes := []blockHash{1, 2, 3, 4}

	var workerSeq sync.Mutex
	nextWorker := 0
	b.ResetTimer()
	b.RunParallel(func(pb *testing.PB) {
		workerSeq.Lock()
		idx := nextWorker % numEndpoints
		nextWorker++
		workerSeq.Unlock()
		id := ids[idx]
		for pb.Next() {
			w.record(id, hashes)
		}
	})
}
