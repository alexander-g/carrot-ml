// @deno-types="wasm-big-image-d-ts"
import {
    initialize as wasm_big_image_initialize, 
    read_image_size,
    type BigImage as BigImageWASM, 
    type Image as WasmImage
} from 'wasm-big-image'



// for convenience
export {WasmImage, BigImageWASM, read_image_size};



let bigimage_wasm: BigImageWASM|null = null;

export async function get_bigimage_wasm(): Promise<BigImageWASM> {
    if(bigimage_wasm == null)
        bigimage_wasm = await wasm_big_image_initialize()
    return bigimage_wasm
}

