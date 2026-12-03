// Adapted from Dias 2.zip, weeks 2-3.
#include <queue>

#include "hqe/quantizer.h"

namespace hqe {

std::vector<Neighbor> search_codes(const CodeStore& store, const float* query, size_t k) {
    if (k == 0) return {};
    auto dc = store.quantizer().distance_computer(query);
    auto worse = [](const Neighbor& a, const Neighbor& b) {
        return a.dist < b.dist || (a.dist == b.dist && a.id < b.id);
    };
    std::priority_queue<Neighbor, std::vector<Neighbor>, decltype(worse)> heap(worse);
    for (uint32_t i = 0; i < store.size(); ++i) {
        const Neighbor c{i, (*dc)(store.code(i))};
        if (heap.size() < k) {
            heap.push(c);
        } else if (worse(c, heap.top())) {
            heap.pop();
            heap.push(c);
        }
    }
    std::vector<Neighbor> out(heap.size());
    for (size_t i = out.size(); i-- > 0;) {
        out[i] = heap.top();
        heap.pop();
    }
    return out;
}

}  // namespace hqe
