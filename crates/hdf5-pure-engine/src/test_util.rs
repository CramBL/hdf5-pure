use heapscope::Alloc;

#[global_allocator]
static ALLOC: Alloc = Alloc::system();
