package sqlite_test

import (
	"context"
	"database/sql"
	"fmt"
	"sync"
	"testing"

	_ "modernc.org/sqlite"

	"github.com/masterkeysrd/loom/embedding"
	"github.com/masterkeysrd/loom/store"
	"github.com/masterkeysrd/loom/store/sqlite"
)

type mockEmbedProvider struct {
	fn func(text string) embedding.Vector
}

func (m *mockEmbedProvider) Name() string { return "mock" }

func (m *mockEmbedProvider) Embed(_ context.Context, req *embedding.Request) (*embedding.Response, error) {
	vecs := make([]embedding.Vector, len(req.Inputs))
	for i, in := range req.Inputs {
		vecs[i] = m.fn(in.Text)
	}
	return &embedding.Response{Model: req.Model, Embeddings: vecs}, nil
}

type testItem struct {
	Name  string   `json:"name"`
	Value int      `json:"value"`
	Tags  []string `json:"tags,omitempty"`
}

func openTestDB(t *testing.T) *sql.DB {
	t.Helper()
	db, err := sql.Open("sqlite", ":memory:")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = db.Close() })
	return db
}

func openTestDBFile(t *testing.T) *sql.DB {
	t.Helper()
	dir := t.TempDir()
	path := dir + "/test.db"
	db, err := sql.Open("sqlite", path)
	if err != nil {
		t.Fatal(err)
	}
	db.SetMaxOpenConns(1)
	db.SetMaxIdleConns(1)
	t.Cleanup(func() { _ = db.Close() })
	return db
}

func TestPutAndGet(t *testing.T) {
	db := openTestDB(t)
	s, err := sqlite.NewStore(db)
	if err != nil {
		t.Fatal(err)
	}

	ctx := context.Background()

	item := testItem{Name: "foo", Value: 42, Tags: []string{"a", "b"}}
	if err := s.Put(ctx, "ns", "key1", item); err != nil {
		t.Fatalf("Put: %v", err)
	}

	var got testItem
	if err := s.Get(ctx, "ns", "key1", &got); err != nil {
		t.Fatalf("Get: %v", err)
	}

	if got.Name != "foo" || got.Value != 42 || len(got.Tags) != 2 {
		t.Fatalf("expected {foo, 42, [a b]}, got {%s, %d, %v}", got.Name, got.Value, got.Tags)
	}
}

func TestGetNotFound(t *testing.T) {
	db := openTestDB(t)
	s, err := sqlite.NewStore(db)
	if err != nil {
		t.Fatal(err)
	}

	ctx := context.Background()

	var got testItem
	err = s.Get(ctx, "ns", "missing", &got)
	if err != store.ErrNotFound {
		t.Fatalf("expected ErrNotFound, got %v", err)
	}
}

func TestPutOverwrite(t *testing.T) {
	db := openTestDB(t)
	s, err := sqlite.NewStore(db)
	if err != nil {
		t.Fatal(err)
	}

	ctx := context.Background()

	item1 := testItem{Name: "first", Value: 1}
	if err := s.Put(ctx, "ns", "key1", item1); err != nil {
		t.Fatalf("Put: %v", err)
	}

	item2 := testItem{Name: "second", Value: 2}
	if err := s.Put(ctx, "ns", "key1", item2); err != nil {
		t.Fatalf("Put: %v", err)
	}

	var got testItem
	if err := s.Get(ctx, "ns", "key1", &got); err != nil {
		t.Fatalf("Get: %v", err)
	}

	if got.Name != "second" || got.Value != 2 {
		t.Fatalf("expected {second, 2}, got {%s, %d}", got.Name, got.Value)
	}
}

func TestSearchAll(t *testing.T) {
	db := openTestDB(t)
	s, err := sqlite.NewStore(db)
	if err != nil {
		t.Fatal(err)
	}

	ctx := context.Background()

	for _, kv := range []struct{ k, name string }{{"a", "alpha"}, {"b", "beta"}, {"c", "gamma"}} {
		if err := s.Put(ctx, "ns", kv.k, testItem{Name: kv.name}); err != nil {
			t.Fatalf("Put %s: %v", kv.k, err)
		}
	}

	var items []testItem
	if err := s.Search(ctx, "ns", &items); err != nil {
		t.Fatalf("Search: %v", err)
	}

	if len(items) != 3 {
		t.Fatalf("expected 3 items, got %d", len(items))
	}
}

func TestSearchWithPrefix(t *testing.T) {
	db := openTestDB(t)
	s, err := sqlite.NewStore(db)
	if err != nil {
		t.Fatal(err)
	}

	ctx := context.Background()

	for _, kv := range []struct{ k, name string }{{"ab:1", "one"}, {"ab:2", "two"}, {"cd:1", "three"}} {
		if err := s.Put(ctx, "ns", kv.k, testItem{Name: kv.name}); err != nil {
			t.Fatalf("Put %s: %v", kv.k, err)
		}
	}

	var items []testItem
	if err := s.Search(ctx, "ns", &items, store.WithKeyPrefix("ab:")); err != nil {
		t.Fatalf("Search: %v", err)
	}

	if len(items) != 2 {
		t.Fatalf("expected 2 items with prefix ab:, got %d", len(items))
	}
}

func TestSearchWithLimitOffset(t *testing.T) {
	db := openTestDB(t)
	s, err := sqlite.NewStore(db)
	if err != nil {
		t.Fatal(err)
	}

	ctx := context.Background()

	for i := range 5 {
		key := fmt.Sprintf("key%d", i)
		if err := s.Put(ctx, "ns", key, testItem{Name: key}); err != nil {
			t.Fatalf("Put %s: %v", key, err)
		}
	}

	var items []testItem
	if err := s.Search(ctx, "ns", &items, store.WithLimit(2), store.WithOffset(1)); err != nil {
		t.Fatalf("Search: %v", err)
	}

	if len(items) != 2 {
		t.Fatalf("expected 2 items with limit=2 offset=1, got %d", len(items))
	}
}

func TestSearchEmptyNamespace(t *testing.T) {
	db := openTestDB(t)
	s, err := sqlite.NewStore(db)
	if err != nil {
		t.Fatal(err)
	}

	ctx := context.Background()

	var items []testItem
	if err := s.Search(ctx, "nonexistent", &items); err != nil {
		t.Fatalf("Search on empty namespace: %v", err)
	}

	if len(items) != 0 {
		t.Fatalf("expected empty slice, got %d items", len(items))
	}
}

func TestDeleteExisting(t *testing.T) {
	db := openTestDB(t)
	s, err := sqlite.NewStore(db)
	if err != nil {
		t.Fatal(err)
	}

	ctx := context.Background()

	if err := s.Put(ctx, "ns", "key1", testItem{Name: "foo"}); err != nil {
		t.Fatalf("Put: %v", err)
	}

	if err := s.Delete(ctx, "ns", "key1"); err != nil {
		t.Fatalf("Delete: %v", err)
	}

	var got testItem
	err = s.Get(ctx, "ns", "key1", &got)
	if err != store.ErrNotFound {
		t.Fatalf("expected ErrNotFound after delete, got %v", err)
	}
}

func TestDeleteIdempotent(t *testing.T) {
	db := openTestDB(t)
	s, err := sqlite.NewStore(db)
	if err != nil {
		t.Fatal(err)
	}

	ctx := context.Background()

	err = s.Delete(ctx, "ns", "missing")
	if err != nil {
		t.Fatalf("Delete missing key should be nil, got %v", err)
	}
}

func TestNamespaceIsolation(t *testing.T) {
	db := openTestDB(t)
	s, err := sqlite.NewStore(db)
	if err != nil {
		t.Fatal(err)
	}

	ctx := context.Background()

	if err := s.Put(ctx, "ns1", "key1", testItem{Name: "from ns1"}); err != nil {
		t.Fatalf("Put ns1: %v", err)
	}
	if err := s.Put(ctx, "ns2", "key1", testItem{Name: "from ns2"}); err != nil {
		t.Fatalf("Put ns2: %v", err)
	}

	var items1, items2 []testItem

	if err := s.Search(ctx, "ns1", &items1); err != nil {
		t.Fatalf("Search ns1: %v", err)
	}
	if err := s.Search(ctx, "ns2", &items2); err != nil {
		t.Fatalf("Search ns2: %v", err)
	}

	if len(items1) != 1 || items1[0].Name != "from ns1" {
		t.Fatalf("ns1: expected {from ns1}, got %v", items1)
	}
	if len(items2) != 1 || items2[0].Name != "from ns2" {
		t.Fatalf("ns2: expected {from ns2}, got %v", items2)
	}
}

func TestMigrationIdempotent(t *testing.T) {
	db := openTestDB(t)

	if err := sqlite.Migrate(db); err != nil {
		t.Fatalf("Migrate first time: %v", err)
	}

	// Calling Migrate again should be safe (no-op).
	if err := sqlite.Migrate(db); err != nil {
		t.Fatalf("Migrate second time: %v", err)
	}

	// Verify the schema is usable.
	s, err := sqlite.NewStore(db)
	if err != nil {
		t.Fatal(err)
	}

	ctx := context.Background()
	if err := s.Put(ctx, "ns", "key1", testItem{Name: "test"}); err != nil {
		t.Fatalf("Put: %v", err)
	}

	var got testItem
	if err := s.Get(ctx, "ns", "key1", &got); err != nil {
		t.Fatalf("Get: %v", err)
	}
	if got.Name != "test" {
		t.Fatalf("expected {test}, got {%s}", got.Name)
	}
}

func TestConcurrentAccess(t *testing.T) {
	db := openTestDBFile(t)
	s, err := sqlite.NewStore(db)
	if err != nil {
		t.Fatal(err)
	}

	ctx := context.Background()

	var wg sync.WaitGroup

	// Phase 1: concurrent writes.
	for i := range 10 {
		wg.Add(1)
		go func(n int) {
			defer wg.Done()
			key := fmt.Sprintf("key%d", n)
			if err := s.Put(ctx, "ns", key, testItem{Name: key, Value: n}); err != nil {
				t.Errorf("Put key%d: %v", n, err)
			}
		}(i)
	}
	wg.Wait()

	// Phase 2: concurrent reads.
	for i := range 10 {
		wg.Add(1)
		go func(n int) {
			defer wg.Done()
			key := fmt.Sprintf("key%d", n)
			var got testItem
			if err := s.Get(ctx, "ns", key, &got); err != nil {
				t.Errorf("Get key%d: %v", n, err)
			}
		}(i)
	}
	wg.Wait()

	var items []testItem
	if err := s.Search(ctx, "ns", &items); err != nil {
		t.Fatalf("Search: %v", err)
	}
	if len(items) != 10 {
		t.Fatalf("expected 10 items after concurrent writes, got %d", len(items))
	}
}

func TestSemanticSearch(t *testing.T) {
	db := openTestDB(t)

	provider := &mockEmbedProvider{
		fn: func(text string) embedding.Vector {
			switch text {
			case "Python tutorial for agents", "programming guides":
				return embedding.Vector{1, 0, 0, 0}
			case "Go concurrency patterns":
				return embedding.Vector{0.8, 0.6, 0, 0}
			case "Sourdough bread recipe":
				return embedding.Vector{0, 1, 0, 0}
			default:
				return embedding.Vector{0, 0, 1, 0}
			}
		},
	}
	embedModel, err := embedding.NewModel(provider, "mock-embed", nil)
	if err != nil {
		t.Fatal(err)
	}

	s, err := sqlite.NewStore(db, sqlite.WithIndex(store.IndexConfig{
		Embed:  embedModel,
		Dims:   4,
		Fields: []string{"name"},
	}))
	if err != nil {
		t.Fatal(err)
	}

	ctx := context.Background()

	if err := s.Put(ctx, "docs", "doc1", testItem{Name: "Sourdough bread recipe"}); err != nil {
		t.Fatalf("Put doc1: %v", err)
	}
	if err := s.Put(ctx, "docs", "doc2", testItem{Name: "Python tutorial for agents"}); err != nil {
		t.Fatalf("Put doc2: %v", err)
	}
	if err := s.Put(ctx, "docs", "doc3", testItem{Name: "Go concurrency patterns"}); err != nil {
		t.Fatalf("Put doc3: %v", err)
	}
	if err := s.Put(ctx, "docs", "doc4", testItem{Name: "Python tutorial for agents"}, store.WithIndexDisabled()); err != nil {
		t.Fatalf("Put doc4: %v", err)
	}

	var results []testItem
	if err := s.Search(ctx, "docs", &results, store.WithQuery("programming guides"), store.WithLimit(2)); err != nil {
		t.Fatalf("Search with query: %v", err)
	}

	if len(results) != 2 {
		t.Fatalf("expected 2 results, got %d", len(results))
	}
	if results[0].Name != "Python tutorial for agents" {
		t.Fatalf("expected top result %q, got %q", "Python tutorial for agents", results[0].Name)
	}
	if results[1].Name != "Go concurrency patterns" {
		t.Fatalf("expected second result %q, got %q", "Go concurrency patterns", results[1].Name)
	}
}

func TestSemanticSearchWithoutIndex(t *testing.T) {
	db := openTestDB(t)
	s, err := sqlite.NewStore(db)
	if err != nil {
		t.Fatal(err)
	}

	ctx := context.Background()
	var results []testItem
	err = s.Search(ctx, "docs", &results, store.WithQuery("query"))
	if err != store.ErrIndexNotConfigured {
		t.Fatalf("expected ErrIndexNotConfigured, got %v", err)
	}
}
