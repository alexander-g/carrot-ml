import type {
    initialize as Iinitialize,
    CARROT_Model,
    CARROT_Output,
    CARROT_Meta,
} from "./carrot-model.d.ts"

// @deno-types="wasm-big-image-d-ts"
import { 
    read_image_size, 
    type ImageSize 
} from 'wasm-big-image'
import { patchwise_inference } from './image_grid.ts'



class CARROT_CellsModel implements CARROT_Model {
    async process_image(
        image: File, 
        px_per_mm: number, 
        progress_callback?: (status: { i: number; n: number; }) => Promise<void> | void
    ): Promise<CARROT_Output | Error> {

        const imagesize: ImageSize|Error = await read_image_size(image)
        if(imagesize instanceof Error)
            return imagesize as Error

        //patchwise_inference(image)

        return new Error('TODO')
    }

    static readonly meta: CARROT_Meta = {
        modeltype: 'carrot-cells'
    }
}




export const initialize:typeof Iinitialize = async (path?:string) => {
    const onnxsource:string|Uint8Array =
        path ?? (await import('./onnxbytes.ts')).onnxbytes
    
    return new CARROT_CellsModel();
}


